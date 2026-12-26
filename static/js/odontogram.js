// DentAI Interactive FDI Two-Digit Odontogram & Chart.js Visualizer

// Universal FDI tooth catalog
const FDI_TEETH = {
    // Upper Arch
    quadrant1: [18, 17, 16, 15, 14, 13, 12, 11], // Patient Upper Right
    quadrant2: [21, 22, 23, 24, 25, 26, 27, 28], // Patient Upper Left
    // Lower Arch
    quadrant4: [48, 47, 46, 45, 44, 43, 42, 41], // Patient Lower Right
    quadrant3: [31, 32, 33, 34, 35, 36, 37, 38]  // Patient Lower Left
};

const TOOTH_NAMES = {
    18: "Upper Right 3rd Molar", 17: "Upper Right 2nd Molar", 16: "Upper Right 1st Molar",
    15: "Upper Right 2nd Premolar", 14: "Upper Right 1st Premolar", 13: "Upper Right Canine",
    12: "Upper Right Lateral Incisor", 11: "Upper Right Central Incisor",
    21: "Upper Left Central Incisor", 22: "Upper Left Lateral Incisor", 23: "Upper Left Canine",
    24: "Upper Left 1st Premolar", 25: "Upper Left 2nd Premolar", 26: "Upper Left 1st Molar",
    27: "Upper Left 2nd Molar", 28: "Upper Left 3rd Molar",
    31: "Lower Left Central Incisor", 32: "Lower Left Lateral Incisor", 33: "Lower Left Canine",
    34: "Lower Left 1st Premolar", 35: "Lower Left 2nd Premolar", 36: "Lower Left 1st Molar",
    37: "Lower Left 2nd Molar", 38: "Lower Left 3rd Molar",
    41: "Lower Right Central Incisor", 42: "Lower Right Lateral Incisor", 43: "Lower Right Canine",
    44: "Lower Right 1st Premolar", 45: "Lower Right 2nd Premolar", 46: "Lower Right 1st Molar",
    47: "Lower Right 2nd Molar", 48: "Lower Right 3rd Molar"
};

let selectedToothNumber = null;

document.addEventListener('DOMContentLoaded', () => {
    renderOdontogram();
    renderConfidenceChart();
});

function renderOdontogram() {
    const container = document.getElementById('odontogramWrapper');
    if (!container) return;

    const findings = window.ANALYSIS_DATA?.findings || [];
    
    // Group findings by tooth number
    const toothFindingsMap = {};
    findings.forEach(f => {
        if (f.tooth_number) {
            toothFindingsMap[f.tooth_number] = toothFindingsMap[f.tooth_number] || [];
            toothFindingsMap[f.tooth_number].push(f);
        }
    });

    let html = `
    <div class="arch-container">
        <!-- Maxillary (Upper) Arch -->
        <div class="arch-row upper-arch">
            <!-- Quadrant 1 (18 to 11) -->
            <div class="quadrant-block quad-1">
                ${FDI_TEETH.quadrant1.map(num => renderToothCell(num, toothFindingsMap[num])).join('')}
            </div>
            <div class="quadrant-divider"></div>
            <!-- Quadrant 2 (21 to 28) -->
            <div class="quadrant-block quad-2">
                ${FDI_TEETH.quadrant2.map(num => renderToothCell(num, toothFindingsMap[num])).join('')}
            </div>
        </div>

        <div class="horizontal-arch-divider">
            <span class="arch-label-text">Maxillary (Upper) &uarr; | Mandibular (Lower) &darr;</span>
        </div>

        <!-- Mandibular (Lower) Arch -->
        <div class="arch-row lower-arch">
            <!-- Quadrant 4 (48 to 41) -->
            <div class="quadrant-block quad-4">
                ${FDI_TEETH.quadrant4.map(num => renderToothCell(num, toothFindingsMap[num])).join('')}
            </div>
            <div class="quadrant-divider"></div>
            <!-- Quadrant 3 (31 to 38) -->
            <div class="quadrant-block quad-3">
                ${FDI_TEETH.quadrant3.map(num => renderToothCell(num, toothFindingsMap[num])).join('')}
            </div>
        </div>
    </div>
    `;

    container.innerHTML = html;

    // Attach click handlers
    document.querySelectorAll('.tooth-cell').forEach(cell => {
        cell.addEventListener('click', () => {
            const fdi = parseInt(cell.dataset.fdi, 10);
            toggleToothFilter(fdi);
        });
    });
}

function renderToothCell(num, toothFindings) {
    let statusClass = '';
    let tooltip = TOOTH_NAMES[num] || `Tooth #${num}`;

    if (toothFindings && toothFindings.length > 0) {
        tooltip += `\nFindings: ${toothFindings.map(f => f.disease_name).join(', ')}`;
        const categories = toothFindings.map(f => f.category);
        if (categories.includes('caries') || categories.includes('intraoral_caries')) {
            statusClass = 'has-caries';
        } else if (categories.includes('periapical_lesion')) {
            statusClass = 'has-lesion';
        } else if (categories.includes('restoration')) {
            statusClass = 'has-restoration';
        } else if (categories.includes('root_canal')) {
            statusClass = 'has-root-canal';
        } else if (categories.includes('bone_loss')) {
            statusClass = 'has-bone-loss';
        }
    }

    // Tooth anatomical crown icon (molar vs incisor vs premolar)
    const isMolar = [18,17,16,26,27,28,36,37,38,46,47,48].includes(num);
    const toothIcon = isMolar
        ? `<svg viewBox="0 0 24 24" class="tooth-icon"><path d="M4 7c0-2 2-4 4-4h8c2 0 4 2 4 4v5c0 4-2 9-4 9s-2-2-4-2-2 2-4 2-4-5-4-9V7z"/></svg>`
        : `<svg viewBox="0 0 24 24" class="tooth-icon"><path d="M7 6c0-2 1.5-3 5-3s5 1 5 3v6c0 5-3 9-5 9s-5-4-5-9V6z"/></svg>`;

    return `
    <div class="tooth-cell ${statusClass}" data-fdi="${num}" title="${tooltip}">
        <span class="tooth-num">${num}</span>
        ${toothIcon}
        <span class="tooth-status-dot"></span>
    </div>
    `;
}

function toggleToothFilter(fdi) {
    if (selectedToothNumber === fdi) {
        filterToothFindings(null);
    } else {
        filterToothFindings(fdi);
    }
}

function filterToothFindings(fdi) {
    selectedToothNumber = fdi;
    const selectedBar = document.getElementById('selectedToothBar');
    const selectedText = document.getElementById('selectedToothText');
    const tableRows = document.querySelectorAll('#findingsTable tbody tr');
    const toothCells = document.querySelectorAll('.tooth-cell');

    // Update active cell class
    toothCells.forEach(cell => {
        if (fdi !== null && parseInt(cell.dataset.fdi, 10) === fdi) {
            cell.classList.add('selected');
        } else {
            cell.classList.remove('selected');
        }
    });

    if (fdi === null) {
        if (selectedBar) selectedBar.classList.add('hidden');
        tableRows.forEach(row => row.style.display = '');
        return;
    }

    if (selectedBar && selectedText) {
        selectedBar.classList.remove('hidden');
        selectedText.textContent = `Filtered to Tooth #${fdi}: ${TOOTH_NAMES[fdi] || 'Tooth location'}`;
    }

    let matchCount = 0;
    tableRows.forEach(row => {
        const rowTooth = row.dataset.tooth;
        if (rowTooth === String(fdi)) {
            row.style.display = '';
            matchCount++;
        } else {
            row.style.display = 'none';
        }
    });
}

function renderConfidenceChart() {
    const ctx = document.getElementById('confidenceChart');
    if (!ctx) return;

    const findings = window.ANALYSIS_DATA?.findings || [];
    
    // Group findings by category and calculate avg confidence
    const catMap = {};
    findings.forEach(f => {
        const name = f.disease_name;
        catMap[name] = catMap[name] || { totalConf: 0, count: 0, color: f.color || '#0284c7' };
        catMap[name].totalConf += (f.confidence * 100);
        catMap[name].count += 1;
    });

    const labels = Object.keys(catMap);
    const confData = labels.map(l => Math.round(catMap[l].totalConf / catMap[l].count));
    const backgroundColors = labels.map(l => catMap[l].color);

    if (labels.length === 0) {
        labels.push('Normal Dentition');
        confData.push(98);
        backgroundColors.push('#10b981');
    }

    new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels.map(l => l.length > 20 ? l.substring(0, 18) + '...' : l),
            datasets: [{
                label: 'AI Diagnostic Confidence (%)',
                data: confData,
                backgroundColor: backgroundColors,
                borderRadius: 4,
                borderWidth: 0
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: {
                    beginAtZero: true,
                    max: 100,
                    ticks: {
                        callback: val => val + '%'
                    },
                    grid: {
                        color: '#f1f5f9'
                    }
                },
                x: {
                    grid: { display: false }
                }
            },
            plugins: {
                legend: { display: false },
                tooltip: {
                    callbacks: {
                        label: ctx => `Confidence: ${ctx.raw}%`
                    }
                }
            }
        }
    });
}

