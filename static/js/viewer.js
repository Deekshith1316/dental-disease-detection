// DentAI Interactive Diagnostic Viewer & Synchronized Pan/Zoom
let currentZoom = 1.0;
let panX = 0;
let panY = 0;
let isPanning = false;
let startX = 0;
let startY = 0;

let overlayCanvas = null;
let overlayCtx = null;

document.addEventListener('DOMContentLoaded', () => {
    initSynchronizedViewer();
    initOverlayCanvas();
});

function initSynchronizedViewer() {
    const viewports = [
        document.getElementById('viewportLeft'),
        document.getElementById('viewportRight')
    ];

    viewports.forEach(vp => {
        if (!vp) return;

        // Mouse Drag Panning
        vp.addEventListener('mousedown', (e) => {
            isPanning = true;
            startX = e.clientX - panX;
            startY = e.clientY - panY;
            vp.style.cursor = 'grabbing';
        });

        // Wheel Zooming
        vp.addEventListener('wheel', (e) => {
            e.preventDefault();
            const delta = e.deltaY > 0 ? 0.9 : 1.1;
            adjustZoom(delta);
        }, { passive: false });
    });

    window.addEventListener('mousemove', (e) => {
        if (!isPanning) return;
        panX = e.clientX - startX;
        panY = e.clientY - startY;
        applyTransform();
    });

    window.addEventListener('mouseup', () => {
        isPanning = false;
        viewports.forEach(vp => {
            if (vp) vp.style.cursor = 'grab';
        });
    });
}

function adjustZoom(factor) {
    currentZoom = Math.min(Math.max(0.5, currentZoom * factor), 5.0);
    applyTransform();
}

function resetZoom() {
    currentZoom = 1.0;
    panX = 0;
    panY = 0;
    applyTransform();
}

function fitToScreen() {
    currentZoom = 1.0;
    panX = 0;
    panY = 0;
    applyTransform();
}

function applyTransform() {
    const imgLeft = document.getElementById('imgOriginal');
    const imgRight = document.getElementById('imgAnnotated');
    const transformStr = `translate(${panX}px, ${panY}px) scale(${currentZoom})`;

    if (imgLeft) imgLeft.style.transform = transformStr;
    if (imgRight) imgRight.style.transform = transformStr;
    if (overlayCanvas) overlayCanvas.style.transform = transformStr;
}

// Canvas Overlay for dynamic layer toggling
function initOverlayCanvas() {
    const viewportRight = document.getElementById('viewportRight');
    const imgRight = document.getElementById('imgAnnotated');
    if (!viewportRight || !imgRight) return;

    overlayCanvas = document.createElement('canvas');
    overlayCanvas.id = 'interactiveOverlayCanvas';
    overlayCanvas.style.position = 'absolute';
    overlayCanvas.style.top = '0';
    overlayCanvas.style.left = '0';
    overlayCanvas.style.width = '100%';
    overlayCanvas.style.height = '100%';
    overlayCanvas.style.pointerEvents = 'none';
    overlayCanvas.style.transformOrigin = 'center center';
    overlayCanvas.style.transition = 'transform 0.05s ease-out';
    
    // Position overlay over viewportRight
    viewportRight.appendChild(overlayCanvas);
    overlayCtx = overlayCanvas.getContext('2d');

    imgRight.onload = () => {
        syncCanvasDimensions();
        drawActiveLayers();
    };

    if (imgRight.complete) {
        syncCanvasDimensions();
        drawActiveLayers();
    }

    window.addEventListener('resize', () => {
        syncCanvasDimensions();
        drawActiveLayers();
    });
}

function syncCanvasDimensions() {
    const imgRight = document.getElementById('imgAnnotated');
    if (!overlayCanvas || !imgRight) return;
    overlayCanvas.width = imgRight.naturalWidth || imgRight.width;
    overlayCanvas.height = imgRight.naturalHeight || imgRight.height;
}

function updateViewerOverlays() {
    drawActiveLayers();
}

function drawActiveLayers() {
    if (!overlayCtx || !overlayCanvas || !window.ANALYSIS_DATA) return;
    
    const showBoxes = document.getElementById('toggleBoxes')?.checked ?? true;
    const showTeeth = document.getElementById('toggleTeeth')?.checked ?? true;
    const showMasks = document.getElementById('toggleMasks')?.checked ?? true;

    // Clear dynamic overlay
    overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);

    const data = window.ANALYSIS_DATA;
    const imgRight = document.getElementById('imgAnnotated');
    const imgLeft = document.getElementById('imgOriginal');

    // If all toggles are active, we can display the pre-rendered annotated backend image.
    // If some toggles are unchecked, we switch the right image background to original and draw selected layers!
    if (showBoxes && showTeeth && showMasks) {
        // Use full server pre-rendered composite
        if (imgRight.dataset.annotatedSrc) {
            imgRight.src = imgRight.dataset.annotatedSrc;
        }
        return;
    }

    // Switch image to clean original and render enabled overlays dynamically
    if (!imgRight.dataset.annotatedSrc) {
        imgRight.dataset.annotatedSrc = imgRight.src;
    }
    if (imgLeft) {
        imgRight.src = imgLeft.src;
    }

    const scaleX = overlayCanvas.width / (imgRight.naturalWidth || overlayCanvas.width);
    const scaleY = overlayCanvas.height / (imgRight.naturalHeight || overlayCanvas.height);

    // 1. Draw Tooth Numbers & Boxes
    if (showTeeth && data.teeth) {
        data.teeth.forEach(t => {
            const [x1, y1, x2, y2] = t.box;
            overlayCtx.strokeStyle = 'rgba(59, 130, 246, 0.7)';
            overlayCtx.lineWidth = 1.5;
            overlayCtx.strokeRect(x1, y1, x2 - x1, y2 - y1);

            if (t.fdi) {
                const badgeText = `#${t.fdi}`;
                overlayCtx.font = 'bold 12px Inter, sans-serif';
                const textWidth = overlayCtx.measureText(badgeText).width;
                
                const isMax = (t.arch || '').includes('Maxillary');
                const by = isMax ? y1 - 4 : y2 + 14;
                
                overlayCtx.fillStyle = '#2563eb';
                overlayCtx.fillRect(x1, by - 12, textWidth + 6, 16);
                
                overlayCtx.fillStyle = '#ffffff';
                overlayCtx.fillText(badgeText, x1 + 3, by);
            }
        });
    }

    // 2. Draw Pathology Boxes
    if (showBoxes && data.findings) {
        data.findings.forEach(f => {
            if (!f.box) return;
            const [x1, y1, x2, y2] = f.box;
            const color = f.color || '#ef4444';

            // Box outline
            overlayCtx.strokeStyle = color;
            overlayCtx.lineWidth = 2.5;
            overlayCtx.strokeRect(x1, y1, x2 - x1, y2 - y1);

            // Shading
            overlayCtx.fillStyle = hexToRgba(color, 0.22);
            overlayCtx.fillRect(x1, y1, x2 - x1, y2 - y1);

            // Label
            const toothStr = f.tooth_number ? `T#${f.tooth_number} ` : '';
            const confStr = `${Math.round(f.confidence * 100)}%`;
            const label = `${toothStr}${f.disease_name} [${confStr}]`;

            overlayCtx.font = 'bold 11px Inter, sans-serif';
            const lw = overlayCtx.measureText(label).width;

            overlayCtx.fillStyle = color;
            overlayCtx.fillRect(x1, y1 - 18, lw + 8, 18);

            overlayCtx.fillStyle = '#ffffff';
            overlayCtx.fillText(label, x1 + 4, y1 - 5);
        });
    }
}

function hexToRgba(hex, alpha) {
    hex = hex.replace('#', '');
    if (hex.length === 6) {
        const r = parseInt(hex.substring(0, 2), 16);
        const g = parseInt(hex.substring(2, 4), 16);
        const b = parseInt(hex.substring(4, 6), 16);
        return `rgba(${r}, ${g}, ${b}, ${alpha})`;
    }
    return `rgba(239, 68, 68, ${alpha})`;
}

