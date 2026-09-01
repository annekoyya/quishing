import sys
sys.path.append('scripts')
from pathlib import Path
import cv2
import joblib
import numpy as np
import pandas as pd
import tempfile
import shutil
from scripts.structural import run as structural_run
from scripts.visual import run as visual_run
from scripts.lexical import decode_qr, extract_scalar_features
import warnings
warnings.filterwarnings('ignore')

def predict_qr_image(image_path, model_path='models/xgboost_fused.pkl', 
                     tfidf_path='models/lexical_tfidf.pkl',
                     scaler_path='models/lexical_scaler.pkl'):
    """
    Predict if a QR code image is phishing or legitimate.
    """
    print(f"📊 Processing: {image_path}")

    # 1. Load model and preprocessors
    model = joblib.load(model_path)
    tfidf = joblib.load(tfidf_path)
    scaler = joblib.load(scaler_path)

    # 2. Read image and detect QR code
    img = cv2.imread(str(image_path))
    if img is None:
        print("❌ Could not read image file. Check the path.")
        return None

    detector = cv2.QRCodeDetector()
    url_data, bbox, _ = detector.detectAndDecode(img)

    if bbox is None:
        print("❌ No QR code detected in the image.")
        print("   Please ensure the QR code is clear and well-lit.")
        return None

    print(f"✅ QR Code detected! Decoded URL: {url_data[:100]}{'...' if len(url_data) > 100 else ''}")
    
    # 3. Create a temporary directory for this single image
    with tempfile.TemporaryDirectory() as temp_dir_str:
        temp_dir = Path(temp_dir_str)
        temp_img_path = temp_dir / 'qr_image.png'
        shutil.copy2(image_path, temp_img_path)

        # Create a manifest file for the single image
        manifest_df = pd.DataFrame({
            'filename': ['qr_image.png'],
            'url': [url_data if url_data else ''],
            'label': [0]  # placeholder
        })
        manifest_path = temp_dir / 'manifest.csv'
        manifest_df.to_csv(manifest_path, index=False)

        # Extract structural features
        print("   Extracting structural features...")
        struct_path = temp_dir / 'structural.csv'
        structural_run(manifest_path, temp_dir, struct_path)

        # Extract visual features
        print("   Extracting visual features...")
        visual_path = temp_dir / 'visual_features.npy'
        labels_path = temp_dir / 'visual_labels.npy'
        visual_run(manifest_path, temp_dir, visual_path, labels_path, 
                   backbone='mobilenet_v2', epochs=0, seed=42)

        # Extract lexical features (using the decoded URL directly)
        print("   Extracting lexical features...")
        decoded_urls = [url_data] if url_data else ['']
        X_tfidf = tfidf.transform(decoded_urls).toarray()
        
        # Scalar features
        if url_data:
            scalar_dict = extract_scalar_features(url_data)
            scalar_features = np.array([list(scalar_dict.values())])
        else:
            scalar_features = np.zeros((1, 9))
        
        scalar_scaled = scaler.transform(scalar_features)
        X_lexical = np.hstack([X_tfidf, scalar_scaled])
        
        # Add has_lexical flag (1 if URL was decoded successfully)
        has_lexical = np.array([[1 if url_data else 0]])
        X_lexical = np.hstack([X_lexical, has_lexical])
        print(f"   Lexical features shape: {X_lexical.shape}")  # Should be (1, 5010)
        
        np.save(temp_dir / 'lexical.npy', X_lexical)
        np.save(temp_dir / 'lexical_labels.npy', np.array([0]))

        # Fuse features
        print("   Fusing features...")
        struct_df = pd.read_csv(struct_path)
        struct_feats = struct_df.drop(columns=['filename', 'label']).to_numpy(dtype=np.float32)
        visual_feats = np.load(visual_path).astype(np.float32)
        lexical_feats = np.load(temp_dir / 'lexical.npy')
        fused = np.concatenate([struct_feats, visual_feats, lexical_feats], axis=1)

        # Predict
        if fused.shape[1] != model.n_features_in_:
            print(f"❌ Feature dimension mismatch: model expects {model.n_features_in_}, got {fused.shape[1]}")
            print(f"   Structural: {struct_feats.shape[1]}, Visual: {visual_feats.shape[1]}, Lexical: {lexical_feats.shape[1]}")
            return None

        proba = model.predict_proba(fused)[:, 1][0]
        prediction = 1 if proba >= 0.65 else 0
        
        print("\n" + "="*50)
        print(f"📊 Prediction Result")
        print("="*50)
        print(f"   Confidence Score: {proba:.4f}")
        print(f"   Classification: {'🛑 PHISHING' if prediction == 1 else '✅ LEGITIMATE'}")
        print("="*50)
        
        return {'url': url_data, 'probability': proba, 'prediction': prediction}

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python predict_single.py /path/to/qr_image.jpg")
        sys.exit(1)
    
    image_path = Path(sys.argv[1])
    if not image_path.exists():
        print(f"❌ Image not found: {image_path}")
        sys.exit(1)
    
    predict_qr_image(image_path)
