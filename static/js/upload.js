// DentAI Upload & Modality Control
document.addEventListener('DOMContentLoaded', () => {
    const dropzone = document.getElementById('dropzone');
    const fileInput = document.getElementById('fileInput');
    const dropzoneEmpty = document.getElementById('dropzoneEmpty');
    const dropzonePreview = document.getElementById('dropzonePreview');
    const previewImg = document.getElementById('previewImg');
    const previewFilename = document.getElementById('previewFilename');
    const previewFilesize = document.getElementById('previewFilesize');
    const dicomBadge = document.getElementById('dicomBadge');
    const btnRemoveFile = document.getElementById('btnRemoveFile');
    const uploadForm = document.getElementById('uploadForm');
    const btnSubmitAnalyze = document.getElementById('btnSubmitAnalyze');
    const analysisLoadingState = document.getElementById('analysisLoadingState');
    const loadingStepText = document.getElementById('loadingStepText');

    const radioXray = document.getElementById('radioXray');
    const radioPhoto = document.getElementById('radioPhoto');
    const modalityXrayLabel = document.getElementById('modalityXrayLabel');
    const modalityPhotoLabel = document.getElementById('modalityPhotoLabel');
    const subtypeWrapper = document.getElementById('subtypeWrapper');
    const modalitySubtype = document.getElementById('modalitySubtype');

    // Modality toggle logic
    function handleModalityChange() {
        if (radioXray.checked) {
            modalityXrayLabel.classList.add('selected');
            modalityPhotoLabel.classList.remove('selected');
            subtypeWrapper.classList.remove('hidden');
        } else {
            modalityPhotoLabel.classList.add('selected');
            modalityXrayLabel.classList.remove('selected');
            subtypeWrapper.classList.add('hidden');
        }
    }

    if (radioXray && radioPhoto) {
        radioXray.addEventListener('change', handleModalityChange);
        radioPhoto.addEventListener('change', handleModalityChange);
        modalityXrayLabel.addEventListener('click', () => { radioXray.checked = true; handleModalityChange(); });
        modalityPhotoLabel.addEventListener('click', () => { radioPhoto.checked = true; handleModalityChange(); });
    }

    // Dropzone Events
    if (dropzone && fileInput) {
        ['dragenter', 'dragover'].forEach(eventName => {
            dropzone.addEventListener(eventName, (e) => {
                e.preventDefault();
                e.stopPropagation();
                dropzone.classList.add('dragover');
            }, false);
        });

        ['dragleave', 'drop'].forEach(eventName => {
            dropzone.addEventListener(eventName, (e) => {
                e.preventDefault();
                e.stopPropagation();
                dropzone.classList.remove('dragover');
            }, false);
        });

        dropzone.addEventListener('drop', (e) => {
            const dt = e.dataTransfer;
            const files = dt.files;
            if (files.length > 0) {
                fileInput.files = files;
                handleFileSelect(files[0]);
            }
        });

        fileInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                handleFileSelect(e.target.files[0]);
            }
        });
    }

    function handleFileSelect(file) {
        const validExtensions = ['jpg', 'jpeg', 'png', 'dcm', 'dicom'];
        const ext = file.name.split('.').pop().toLowerCase();

        if (!validExtensions.includes(ext)) {
            alert("Invalid file format. Please upload a dental JPG, PNG, or DICOM (.dcm) file.");
            fileInput.value = '';
            return;
        }

        // Check size (Max 32MB)
        if (file.size > 32 * 1024 * 1024) {
            alert("File is too large. Maximum supported dental file size is 32MB.");
            fileInput.value = '';
            return;
        }

        previewFilename.textContent = file.name;
        previewFilesize.textContent = formatBytes(file.size);

        if (ext === 'dcm' || ext === 'dicom') {
            previewImg.classList.add('hidden');
            dicomBadge.classList.remove('hidden');
            // Auto switch to X-ray
            radioXray.checked = true;
            handleModalityChange();
        } else {
            dicomBadge.classList.add('hidden');
            previewImg.classList.remove('hidden');
            const reader = new FileReader();
            reader.onload = (e) => {
                previewImg.src = e.target.result;
            };
            reader.readAsDataURL(file);
        }

        dropzoneEmpty.classList.add('hidden');
        dropzonePreview.classList.remove('hidden');
    }

    if (btnRemoveFile) {
        btnRemoveFile.addEventListener('click', (e) => {
            e.stopPropagation();
            fileInput.value = '';
            dropzonePreview.classList.add('hidden');
            dropzoneEmpty.classList.remove('hidden');
            previewImg.src = '';
        });
    }

    // Submit & Progress Simulation
    if (uploadForm) {
        uploadForm.addEventListener('submit', (e) => {
            if (!fileInput.files || fileInput.files.length === 0) {
                // If a sample was selected or hidden file is present, let it submit
                const sampleParam = document.getElementById('selectedSampleFile');
                if (!sampleParam || !sampleParam.value) {
                    e.preventDefault();
                    alert("Please select a radiograph or intraoral image to analyze.");
                    return;
                }
            }

            btnSubmitAnalyze.classList.add('hidden');
            analysisLoadingState.classList.remove('hidden');

            const steps = [
                "1. Anonymizing metadata & verifying clinical image quality...",
                "2. Preprocessing radiograph & applying adaptive histogram equalization...",
                "3. Segmenting anatomical structures (enamel, dentin, pulp, root, bone)...",
                "4. Enumerating teeth via FDI two-digit standard...",
                "5. Detecting dental caries, apical lesions, and periodontal conditions...",
                "6. Generating comprehensive diagnostic overlay and findings report..."
            ];

            let stepIdx = 0;
            const interval = setInterval(() => {
                stepIdx = (stepIdx + 1) % steps.length;
                loadingStepText.textContent = steps[stepIdx];
            }, 600);
        });
    }

    function formatBytes(bytes, decimals = 1) {
        if (bytes === 0) return '0 Bytes';
        const k = 1024;
        const dm = decimals < 0 ? 0 : decimals;
        const sizes = ['Bytes', 'KB', 'MB', 'GB'];
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        return parseFloat((bytes / Math.pow(k, i)).toFixed(dm)) + ' ' + sizes[i];
    }
});

// Quick Sample Case Loader
function loadSampleCase(filename, modality, subtype) {
    window.location.href = `/sample/${filename}?subtype=${subtype || 'panoramic'}`;
}

