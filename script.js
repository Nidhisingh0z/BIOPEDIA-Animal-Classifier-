const MODEL_URL = "https://teachablemachine.withgoogle.com/models/iYkm2bHJW/";

let model, maxPredictions, labelContainer;

async function loadModel() {
    const modelURL = MODEL_URL + "model.json";
    const metadataURL = MODEL_URL + "metadata.json";
    model = await tmImage.load(modelURL, metadataURL);
    maxPredictions = model.getTotalClasses();
    labelContainer = document.getElementById("label-container");
}

async function init() {
    await loadModel();
    const flip = true;
    const webcam = new tmImage.Webcam(224, 224, flip);
    await webcam.setup();
    await webcam.play();
    document.getElementById("webcam-container").appendChild(webcam.canvas);

    async function loop() {
        webcam.update();
        await predict(webcam.canvas);
        window.requestAnimationFrame(loop);
    }
    loop();
}

async function handleUpload(event) {
    const file = event.target.files[0];
    if (!file) return;
    const img = document.getElementById("preview");
    img.src = URL.createObjectURL(file);
    img.onload = async () => {
        await loadModel();
        await predict(img);
    };
}

// Drag & Drop
const dropZone = document.getElementById("drop-zone");
dropZone.addEventListener("dragover", e => {
    e.preventDefault();
    dropZone.classList.add("dragover");
});
dropZone.addEventListener("dragleave", () => {
    dropZone.classList.remove("dragover");
});
dropZone.addEventListener("drop", e => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    const file = e.dataTransfer.files[0];
    if (file) {
        const img = document.getElementById("preview");
        img.src = URL.createObjectURL(file);
        img.onload = async () => {
            await loadModel();
            await predict(img);
        };
    }
});

async function predict(source) {
    const prediction = await model.predict(source);

    // Find highest probability class
    let bestClass = prediction[0].className;
    let bestProb = prediction[0].probability;
    for (let i = 1; i < prediction.length; i++) {
        if (prediction[i].probability > bestProb) {
            bestClass = prediction[i].className;
            bestProb = prediction[i].probability;
        }
    }

    document.getElementById("classification-result").innerHTML =
        "Predicted: " + bestClass + " (" + bestProb.toFixed(2) + ")";

    labelContainer.innerHTML = "";
    prediction.forEach(p => {
        const prob = (p.probability * 100).toFixed(1);
        let cssClass = "";
        if (p.className.toLowerCase().includes("terrestrial")) cssClass = "terrestrial";
        else if (p.className.toLowerCase().includes("aerial")) cssClass = "aerial";
        else if (p.className.toLowerCase().includes("aquatic")) cssClass = "aquatic";

        const bar = `<div class="bar ${cssClass}" style="width:${prob}%">${p.className}: ${prob}%</div>`;
        labelContainer.innerHTML += bar;
    });
}


