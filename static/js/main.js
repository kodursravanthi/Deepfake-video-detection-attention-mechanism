function startScan() {
    const scanLine = document.getElementById('scan-line');
    const statusText = document.getElementById('status-text');
    const btn = document.getElementById('analyze-btn');

    if(scanLine) {
        scanLine.style.display = 'block';
        if(statusText) {
            statusText.innerHTML = "EXTRACTING FRAMES... INITIALIZING ViT MODEL...";
            statusText.style.color = "var(--neon-cyan)";
        }
        if(btn) {
            btn.innerHTML = "PROCESSING...";
            btn.style.opacity = "0.7";
            btn.style.cursor = "not-allowed";
        }
    }
}

// Preview uploaded video
const fileInput = document.getElementById('videoInput');
if(fileInput) {
    fileInput.onchange = function(e) {
        const file = e.target.files[0];
        const video = document.getElementById('videoPreview');
        const placeholder = document.getElementById('placeholder');
        
        if (file) {
            video.src = URL.createObjectURL(file);
            video.style.display = 'block';
            if(placeholder) placeholder.style.display = 'none';
        }
    }
}