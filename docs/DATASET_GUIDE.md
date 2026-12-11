# Adding & Preparing Medical Imaging Datasets

## Supported Formats
- **Standard Images:** `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`
- **ZIP Archives:** Nested folder structure (e.g. `Normal/*.png`, `Pneumonia/*.png`) or a `manifest.csv` / `labels.csv` containing `filename,label,patient_id`
- **DICOM:** `.dcm`, `.dicom` via `pydicom` with automatic intensity windowing, `MONOCHROME1` inversion handling, and stripping of patient-identifiable tags (`PatientName`, `PatientID`, `PatientBirthDate`, `AccessionNumber`, etc.).

## Steps to Upload via UI
1. Sign in as **Admin / Researcher** (`admin@medalstudio.org`).
2. Select or create a project in **Projects**.
3. Open **Datasets & Splits**.
4. Either drag & drop your image files / ZIP archive OR click **Chest X-Ray (110)** / **Multi-Organ CT (105)** to load the bundled open-licensed samples.
5. Verify the generated `train_pool`, `val`, and `test` split counts and duplicate rejection report.
