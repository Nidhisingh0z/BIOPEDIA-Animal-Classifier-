const MODEL_URL = "https://teachablemachine.withgoogle.com/models/iYkm2bHJW/";

let model = null;
let maxPredictions = 0;
let labelContainer = null;
let modelLoadPromise = null;

const viewfinder = document.getElementById("viewfinder");
const viewfinderHint = document.getElementById("viewfinder-hint");
const webcamContainer = document.getElementById("webcam-container");
const previewImg = document.getElementById("preview");
const resultEl = document.getElementById("classification-result");
const startBtn = document.getElementById("start-btn");
const dropZone = document.getElementById("drop-zone");

let webcam = null;

// ---------- Model loading (cached, resilient) ----------
function loadModel() {
    if (modelLoadPromise) return modelLoadPromise;
    modelLoadPromise = (async () => {
        try {
            const modelURL = MODEL_URL + "model.json";
            const metadataURL = MODEL_URL + "metadata.json";
            model = await tmImage.load(modelURL, metadataURL);
            maxPredictions = model.getTotalClasses();
            labelContainer = document.getElementById("label-container");
            return model;
        } catch (err) {
            modelLoadPromise = null; // allow retry
            resultEl.textContent = "Couldn't load the base model. Check your connection and try again.";
            console.error("Model load failed:", err);
            throw err;
        }
    })();
    return modelLoadPromise;
}

// ---------- Webcam ----------
async function init() {
    try {
        startBtn.disabled = true;
        startBtn.textContent = "Starting…";
        await loadModel();

        if (webcam) {
            await webcam.stop();
            webcamContainer.innerHTML = "";
        }

        const flip = true;
        webcam = new tmImage.Webcam(224, 224, flip);
        await webcam.setup();
        await webcam.play();

        webcamContainer.innerHTML = "";
        webcamContainer.appendChild(webcam.canvas);
        webcamContainer.classList.add("active");
        previewImg.classList.remove("active");
        viewfinderHint.style.display = "none";

        startBtn.textContent = "Restart Camera";
        currentSpeciesName = null;
        lastLookedUpSpecies = null;
        loop();
    } catch (err) {
        console.error("Camera start failed:", err);
        resultEl.textContent = "Couldn't access the camera. Check permissions and try again.";
        startBtn.textContent = "Start Camera";
    } finally {
        startBtn.disabled = false;
    }
}

async function loop() {
    if (!webcam) return;
    webcam.update();
    await predict(webcam.canvas);
    window.requestAnimationFrame(loop);
}

// ---------- Upload & drag/drop ----------
async function handleUpload(event) {
    const file = event.target.files[0];
    if (!file) return;
    await loadFromFile(file);
}

async function loadFromFile(file) {
    try {
        if (webcam) {
            await webcam.stop();
            webcam = null;
            webcamContainer.classList.remove("active");
            webcamContainer.innerHTML = "";
        }
        await loadModel();

        previewImg.src = URL.createObjectURL(file);
        previewImg.classList.add("active");
        viewfinderHint.style.display = "none";
        currentSpeciesName = null;
        lastLookedUpSpecies = null;

        previewImg.onload = async () => {
            await predict(previewImg);
        };
    } catch (err) {
        console.error("Failed to process uploaded image:", err);
        resultEl.textContent = "Couldn't read that image. Try a different file.";
    }
}

dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
});
dropZone.addEventListener("dragleave", () => {
    dropZone.classList.remove("dragover");
});
dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    const file = e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) loadFromFile(file);
});

// ---------- General image recognizer (MobileNet / ImageNet) ----------
// Used to put an actual name to the photo, since the custom model above
// only classifies into broad habitat buckets.
let imagenetModel = null;
let imagenetLoadPromise = null;

function loadImagenetModel() {
    if (imagenetLoadPromise) return imagenetLoadPromise;
    imagenetLoadPromise = (async () => {
        try {
            imagenetModel = await mobilenet.load();
            return imagenetModel;
        } catch (err) {
            imagenetLoadPromise = null;
            console.error("Image recognizer failed to load:", err);
            throw err;
        }
    })();
    return imagenetLoadPromise;
}

let lastIdentifyCheck = 0;
const IDENTIFY_INTERVAL_MS = 900; // throttle so we don't re-run every animation frame

// Identify what's in the photo two ways at once:
//  1. A general name + Wikipedia summary (always runs, via MobileNet).
//  2. A check against the user's own trained field-guide labels (runs
//     alongside it, shown in a separate panel, if a confident match exists).
async function identify(source) {
    const now = Date.now();
    if (now - lastIdentifyCheck < IDENTIFY_INTERVAL_MS) return;
    lastIdentifyCheck = now;

    try {
        const net = await loadImagenetModel();
        const predictions = await net.classify(source, 3);
        if (predictions && predictions.length) {
            showSpeciesInfo(predictions[0].className, predictions[0].probability);
        }
    } catch (err) {
        console.error("Image identification failed:", err);
    }

    if (transferModel && trainedLabels.length) {
        try {
            await ensureFeatureExtractor();
            const input = imageToInputTensor(source);
            const { probsArr, featuresArr } = tf.tidy(() => {
                const features = featureExtractor.predict(input).reshape([1, -1]);
                const probs = transferModel.predict(features).dataSync();
                return { probsArr: probs, featuresArr: features.dataSync() };
            });
            input.dispose();

            let bestIdx = 0;
            for (let i = 1; i < probsArr.length; i++) {
                if (probsArr[i] > probsArr[bestIdx]) bestIdx = i;
            }

            // Note: with only 2 trained labels, softmax guarantees one class
            // scores >50% for virtually any input, so a low bar here would
            // make this panel "match" on every photo. Require a genuinely
            // confident, well-separated top prediction instead.
            const secondBest = probsArr
                .filter((_, i) => i !== bestIdx)
                .reduce((max, p) => Math.max(max, p), 0);
            const isConfident =
                probsArr[bestIdx] > FIELD_GUIDE_MATCH_THRESHOLD &&
                probsArr[bestIdx] - secondBest > FIELD_GUIDE_MATCH_MARGIN;

            // Confidence isn't enough on its own (see note on
            // FIELD_GUIDE_DISTANCE_SLACK above) — also require the photo to
            // actually sit near the training photos for that label.
            const predictedLabel = trainedLabels[bestIdx].toLowerCase();
            const centroidInfo = fieldGuideCentroids[predictedLabel];
            let looksLikeTrainingData = true; // fall back to old behavior if no centroid data saved (e.g. an older trained model)
            if (centroidInfo) {
                const dist = euclideanDistance(featuresArr, centroidInfo.centroid);
                looksLikeTrainingData = dist <= centroidInfo.maxDist * FIELD_GUIDE_DISTANCE_SLACK;
            }

            if (isConfident && looksLikeTrainingData) {
                showFieldGuideMatch(trainedLabels[bestIdx], probsArr[bestIdx]);
            } else {
                hideFieldGuideMatch();
            }
        } catch (err) {
            console.error("Field guide identification failed:", err);
        }
    } else {
        hideFieldGuideMatch();
    }
}

// ---------- Prediction & display ----------
function habitatClass(name) {
    const n = name.toLowerCase();
    if (n.includes("terrestrial")) return "terrestrial";
    if (n.includes("aerial")) return "aerial";
    if (n.includes("aquatic")) return "aquatic";
    return "other";
}

// Clean up a label for lookup/display. Handles both:
//  - the custom model's habitat-tagged labels, e.g. "Terrestrial - Red Fox"
//  - MobileNet's comma-separated synonym labels, e.g. "red fox, Vulpes vulpes"
function extractSpeciesName(className) {
    let name = className.split(",")[0];
    return name
        .replace(/terrestrial/gi, "")
        .replace(/aerial/gi, "")
        .replace(/aquatic/gi, "")
        .replace(/[()–\-:_]/g, " ")
        .replace(/\s+/g, " ")
        .trim();
}

// ---------- General ID + Wikipedia lookup ----------
const speciesInfoEl = document.getElementById("species-info");
const speciesNameEl = document.getElementById("species-name");
const speciesDescEl = document.getElementById("species-desc");
const speciesLinkEl = document.getElementById("species-link");

const speciesCache = new Map();
let lastLookedUpSpecies = null;
let lookupToken = 0;

// Remembers the two halves of the main stamp so either one can update
// independently: the habitat guess (from the custom model, set in predict())
// and the species name (from MobileNet, set in showSpeciesInfo() below).
let currentHabitatClass = null;
let currentHabitatProb = null;
let currentSpeciesName = null;

function updateStamp() {
    if (currentHabitatClass === null) return;
    const habitatPart = `${currentHabitatClass} — ${(currentHabitatProb * 100).toFixed(0)}% confidence`;
    resultEl.textContent = currentSpeciesName
        ? `Best guess: ${currentSpeciesName} (${habitatPart})`
        : `Best guess: ${habitatPart}`;
}

async function showSpeciesInfo(className, probability) {
    const speciesName = extractSpeciesName(className);
    if (!speciesName) return;

    // Update the main stamp as soon as we have a name, even if we've already
    // looked this species up before (so the stamp doesn't lag behind).
    currentSpeciesName = speciesName;
    updateStamp();

    // Avoid re-fetching on every animation frame while the same class stays on top.
    if (speciesName.toLowerCase() === lastLookedUpSpecies) return;
    lastLookedUpSpecies = speciesName.toLowerCase();

    const thisLookup = ++lookupToken;

    speciesInfoEl.hidden = false;
    speciesNameEl.textContent = speciesName;
    speciesLinkEl.style.display = "none";

    if (speciesCache.has(speciesName.toLowerCase())) {
        renderSpeciesInfo(speciesCache.get(speciesName.toLowerCase()));
        return;
    }

    speciesDescEl.textContent = "Looking up species notes…";
    speciesDescEl.className = "loading";

    try {
        const res = await fetch(
            `https://en.wikipedia.org/api/rest_v1/page/summary/${encodeURIComponent(speciesName)}`
        );
        if (thisLookup !== lookupToken) return; // a newer lookup superseded this one
        if (!res.ok) throw new Error(`Lookup failed (${res.status})`);
        const data = await res.json();
        const info = {
            title: data.title || speciesName,
            extract: data.extract || "No summary available for this species.",
            url: data.content_urls && data.content_urls.desktop ? data.content_urls.desktop.page : null,
        };
        speciesCache.set(speciesName.toLowerCase(), info);
        renderSpeciesInfo(info);
    } catch (err) {
        if (thisLookup !== lookupToken) return;
        console.error("Species lookup failed:", err);
        speciesDescEl.textContent = "Couldn't find species notes for this guess.";
        speciesDescEl.className = "error";
    }
}

function renderSpeciesInfo(info) {
    speciesNameEl.textContent = info.title;
    speciesDescEl.textContent = info.extract;
    speciesDescEl.className = "";
    if (info.url) {
        speciesLinkEl.href = info.url;
        speciesLinkEl.style.display = "inline";
    } else {
        speciesLinkEl.style.display = "none";
    }
}

// ---------- Field-guide match (your own trained labels + saved notes) ----------
const fieldGuideMatchEl = document.getElementById("field-guide-match");
const fieldGuideNameEl = document.getElementById("field-guide-name");
const fieldGuideNotesEl = document.getElementById("field-guide-notes");

function showFieldGuideMatch(label, probability) {
    fieldGuideMatchEl.hidden = false;
    fieldGuideNameEl.textContent = label;
    const entry = fieldGuideEntries[label.toLowerCase()];
    fieldGuideNotesEl.textContent =
        entry && entry.notes ? entry.notes : "No field notes saved for this label yet — add some below.";
}

function hideFieldGuideMatch() {
    fieldGuideMatchEl.hidden = true;
}

// How sure the model needs to be before we call it a real match. High bar
// because with few trained labels a plain "highest score" is nearly always
// >50% — that's not the same thing as actually recognizing the specimen.
const FIELD_GUIDE_MATCH_THRESHOLD = 0.85;
// The winning label also needs to clearly beat the runner-up, not just
// narrowly edge it out.
const FIELD_GUIDE_MATCH_MARGIN = 0.3;
// Confidence alone isn't enough: softmax always spreads 100% across whatever
// labels were trained, so a photo of something never seen before (a flamingo,
// say, when you only trained "dove" and "gull") can still come out looking
// "very confident" even though it's nothing like either. To catch that, we
// also check how far the photo's own features sit from the actual training
// photos for the predicted label, in raw feature space — and only call it a
// match if it's genuinely close to something real, not just the least-wrong
// option among the labels available.
const FIELD_GUIDE_DISTANCE_SLACK = 1.35; // allowed distance = slack × largest distance seen while training

function euclideanDistance(a, b) {
    let sum = 0;
    for (let i = 0; i < a.length; i++) {
        const diff = a[i] - b[i];
        sum += diff * diff;
    }
    return Math.sqrt(sum);
}

async function predict(source) {
    if (!model) return;

    viewfinder.classList.add("scanning");
    let prediction;
    try {
        prediction = await model.predict(source);
    } catch (err) {
        console.error("Prediction failed:", err);
        viewfinder.classList.remove("scanning");
        return;
    }
    viewfinder.classList.remove("scanning");

    let bestClass = prediction[0].className;
    let bestProb = prediction[0].probability;
    for (let i = 1; i < prediction.length; i++) {
        if (prediction[i].probability > bestProb) {
            bestClass = prediction[i].className;
            bestProb = prediction[i].probability;
        }
    }

    currentHabitatClass = bestClass;
    currentHabitatProb = bestProb;
    updateStamp();
    identify(source);

    if (!labelContainer) return;
    labelContainer.innerHTML = "";
    prediction
        .slice()
        .sort((a, b) => b.probability - a.probability)
        .forEach((p) => {
            const prob = (p.probability * 100).toFixed(1);
            const cls = habitatClass(p.className);
            const bar = document.createElement("div");
            bar.className = `bar ${cls}`;
            bar.style.width = `${Math.max(prob, 4)}%`;
            bar.textContent = `${p.className}: ${prob}%`;
            labelContainer.appendChild(bar);
        });
}

// ================= Transfer learning (retrain) + persistence =================
const FIELD_GUIDE_ENTRIES_KEY = "fieldGuide:entries";
const FIELD_GUIDE_LABELS_KEY = "fieldGuide:labels";
const FIELD_GUIDE_CENTROIDS_KEY = "fieldGuide:centroids";
const FIELD_GUIDE_MODEL_URL = "indexeddb://field-guide-classifier";

let trainingData = [];
let transferModel = null;
let featureExtractor = null;
let trainedLabels = [];
let fieldGuideCentroids = {}; // label (lowercase) -> { centroid: number[], maxDist: number }
let pendingNotes = {}; // label (lowercase) -> notes typed before training

const trainUploadInput = document.getElementById("train-upload");
const trainLabelInput = document.getElementById("train-label");
const trainNotesInput = document.getElementById("train-notes");
const trainDropZone = document.getElementById("train-drop-zone");
const trainingStatus = document.getElementById("training-status");
const fieldGuideListEl = document.getElementById("field-guide-list");

function logStatus(msg) {
    trainingStatus.textContent = msg;
}

function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str;
    return div.innerHTML;
}

function loadFieldGuideEntries() {
    try {
        return JSON.parse(localStorage.getItem(FIELD_GUIDE_ENTRIES_KEY) || "{}");
    } catch (err) {
        console.error("Couldn't read saved field guide entries:", err);
        return {};
    }
}

function saveFieldGuideEntries() {
    try {
        localStorage.setItem(FIELD_GUIDE_ENTRIES_KEY, JSON.stringify(fieldGuideEntries));
    } catch (err) {
        console.error("Couldn't save field guide entries:", err);
    }
}

let fieldGuideEntries = loadFieldGuideEntries();

function renderFieldGuideList() {
    const keys = Object.keys(fieldGuideEntries);
    const countBadge = document.getElementById("field-guide-count");
    if (countBadge) countBadge.textContent = keys.length;

    if (!keys.length) {
        fieldGuideListEl.innerHTML = '<li class="empty">No entries yet — train your first specimen above.</li>';
        return;
    }
    fieldGuideListEl.innerHTML = keys
        .sort()
        .map((key) => {
            const entry = fieldGuideEntries[key];
            const label = entry.label || key;
            const notes = entry.notes ? escapeHtml(entry.notes) : "<em>No notes added.</em>";
            return `<li><strong>${escapeHtml(label)}</strong>${notes}</li>`;
        })
        .join("");
}

// Add photos to the in-memory training set, whether they came from the file
// picker or a drag-and-drop.
function addTrainingFiles(files, label) {
    if (!files || !files.length) return;
    const notes = trainNotesInput.value.trim();
    if (notes) pendingNotes[label.toLowerCase()] = notes;

    let loaded = 0;
    for (const file of files) {
        if (!file.type || !file.type.startsWith("image/")) continue;
        const img = new Image();
        img.src = URL.createObjectURL(file);
        img.onload = () => {
            trainingData.push({ image: img, label });
            loaded++;
            logStatus(`Added ${loaded} photo(s) for "${label}". Total samples: ${trainingData.length}.`);
        };
    }
}

trainUploadInput.addEventListener("change", (event) => {
    const label = trainLabelInput.value.trim();
    if (!label) {
        alert("Enter a label before choosing photos.");
        event.target.value = "";
        return;
    }
    addTrainingFiles(event.target.files, label);
});

trainDropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    trainDropZone.classList.add("dragover");
});
trainDropZone.addEventListener("dragleave", () => {
    trainDropZone.classList.remove("dragover");
});
trainDropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    trainDropZone.classList.remove("dragover");
    const label = trainLabelInput.value.trim();
    if (!label) {
        alert("Enter a label before dropping photos.");
        return;
    }
    addTrainingFiles(e.dataTransfer.files, label);
});

// Build (once) the frozen feature extractor from the base model — this is
// independent of how many labels the user has trained.
async function ensureFeatureExtractor() {
    if (featureExtractor) return featureExtractor;
    await loadModel();
    const layers = model.model.layers;
    // Use the output of the second-to-last layer as a frozen feature vector,
    // rather than the model's own final classification layer.
    const featureLayer = layers[layers.length - 2];
    featureExtractor = tf.model({
        inputs: model.model.inputs,
        outputs: featureLayer.output,
    });
    return featureExtractor;
}

// Build a small classifier head on top of the frozen features.
async function buildTransferModel(numClasses) {
    await ensureFeatureExtractor();

    transferModel = tf.sequential();
    transferModel.add(
        tf.layers.dense({
            units: 64,
            activation: "relu",
            inputShape: featureExtractor.outputs[0].shape.slice(1),
        })
    );
    transferModel.add(tf.layers.dense({ units: numClasses, activation: "softmax" }));
    transferModel.compile({
        optimizer: tf.train.adam(0.001),
        loss: "categoricalCrossentropy",
        metrics: ["accuracy"],
    });
}

function imageToInputTensor(img) {
    return tf.tidy(() =>
        tf.browser
            .fromPixels(img)
            .resizeBilinear([224, 224])
            .toFloat()
            .div(tf.scalar(127.5))
            .sub(tf.scalar(1))
            .expandDims()
    );
}

async function trainModel() {
    if (trainingData.length === 0) {
        alert("No training photos added yet.");
        return;
    }

    trainedLabels = [...new Set(trainingData.map((d) => d.label))];
    if (trainedLabels.length < 2) {
        alert("Add photos for at least two different labels so the model has something to tell apart.");
        return;
    }

    logStatus("Loading base model…");
    await buildTransferModel(trainedLabels.length);

    logStatus("Extracting features from reference photos…");
    const featureTensors = [];
    const labelIndices = [];

    for (const d of trainingData) {
        const input = imageToInputTensor(d.image);
        const features = tf.tidy(() => featureExtractor.predict(input).reshape([-1]));
        input.dispose();
        featureTensors.push(features);
        labelIndices.push(trainedLabels.indexOf(d.label));
    }

    const xs = tf.stack(featureTensors);
    const ys = tf.oneHot(tf.tensor1d(labelIndices, "int32"), trainedLabels.length);
    const featuresArrAll = xs.arraySync(); // raw per-sample feature vectors, kept for centroid calc below
    featureTensors.forEach((t) => t.dispose());

    logStatus("Training…");
    try {
        await transferModel.fit(xs, ys, {
            epochs: 15,
            shuffle: true,
            callbacks: {
                onEpochEnd: (epoch, logs) => {
                    logStatus(
                        `Epoch ${epoch + 1}/15 — loss ${logs.loss.toFixed(3)}, accuracy ${(logs.acc * 100).toFixed(1)}%`
                    );
                },
            },
        });

        // Save each trained label's notes (and remember the label list + model
        // itself) so it's all still here next time the page loads.
        trainedLabels.forEach((label) => {
            const key = label.toLowerCase();
            const existing = fieldGuideEntries[key] || {};
            fieldGuideEntries[key] = {
                label,
                notes: pendingNotes[key] || existing.notes || "",
                updatedAt: new Date().toISOString(),
            };
        });
        saveFieldGuideEntries();
        renderFieldGuideList();
        pendingNotes = {};
        trainNotesInput.value = "";

        // Compute a feature-space centroid (and how spread out the training
        // photos were) per label. Used later to tell "this actually looks
        // like the label" apart from "this was merely the least-bad option".
        fieldGuideCentroids = {};
        trainedLabels.forEach((label, idx) => {
            const key = label.toLowerCase();
            const samples = featuresArrAll.filter((_, i) => labelIndices[i] === idx);
            const dim = samples[0].length;
            const centroid = new Array(dim).fill(0);
            samples.forEach((s) => {
                for (let d = 0; d < dim; d++) centroid[d] += s[d];
            });
            for (let d = 0; d < dim; d++) centroid[d] /= samples.length;
            const maxDist = samples.reduce((max, s) => Math.max(max, euclideanDistance(s, centroid)), 0);
            fieldGuideCentroids[key] = { centroid, maxDist };
        });

        try {
            await transferModel.save(FIELD_GUIDE_MODEL_URL);
            localStorage.setItem(FIELD_GUIDE_LABELS_KEY, JSON.stringify(trainedLabels));
            localStorage.setItem(FIELD_GUIDE_CENTROIDS_KEY, JSON.stringify(fieldGuideCentroids));
            logStatus(
                `Training complete and saved. Labels: ${trainedLabels.join(", ")}. This will be recognized next time you open the app.`
            );
        } catch (saveErr) {
            console.error("Couldn't persist trained model:", saveErr);
            logStatus(
                `Training complete. Labels: ${trainedLabels.join(", ")}. (Couldn't save the model for next time — it'll work for this session only.)`
            );
        }
    } catch (err) {
        console.error("Training failed:", err);
        logStatus("Training failed. See console for details.");
    } finally {
        xs.dispose();
        ys.dispose();
    }
}

// Restore a previously trained field-guide classifier (and its labels) from
// the browser's IndexedDB/localStorage, if one was saved on an earlier visit.
async function restoreFieldGuideModel() {
    try {
        const savedLabels = JSON.parse(localStorage.getItem(FIELD_GUIDE_LABELS_KEY) || "null");
        if (!savedLabels || !savedLabels.length) return;
        transferModel = await tf.loadLayersModel(FIELD_GUIDE_MODEL_URL);
        trainedLabels = savedLabels;
        fieldGuideCentroids = JSON.parse(localStorage.getItem(FIELD_GUIDE_CENTROIDS_KEY) || "{}");
        logStatus(`Restored a previously trained field guide (${trainedLabels.join(", ")}).`);
    } catch (err) {
        console.log("No previously trained field guide model found (or it couldn't be loaded).", err);
    }
}

renderFieldGuideList();
restoreFieldGuideModel();



