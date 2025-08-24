🎵 Urban Sound Classification Project

 Overview
This project implements an audio classification system using the UrbanSound8K dataset to identify and classify environmental sounds. The current implementation achieves **60-70% accuracy** using MFCC features and a Convolutional Neural Network (CNN) architecture.

🎯 Project Goals
- Classify environmental audio samples into 10 distinct categories
- Demonstrate audio feature extraction techniques
- Implement deep learning models for audio classification
- Provide a foundation for further audio analysis research

📊 Dataset Information

UrbanSound8K Dataset
- **Source**: [Kaggle - Urban Sound Classification](https://www.kaggle.com/datasets/chrisfilo/urbansound8k)
- **License**: Creative Commons Attribution 4.0 International
- **Total Samples**: 8,732 audio files
- **Audio Format**: WAV files
- **Duration**: Variable (mostly 4-second clips)
- **Sample Rate**: 22,050 Hz

### Audio Classes (10 categories)
| Class ID | Class Name | Description | Sample Count |
|----------|------------|-------------|--------------|
| 0 | air_conditioner | HVAC systems, fans | ~1,000 |
| 1 | car_horn | Vehicle horns, beeps | ~400 |
| 2 | children_playing | Kids playing, laughing | ~1,000 |
| 3 | dog_bark | Dog barking sounds | ~1,000 |
| 4 | drilling | Construction drilling | ~1,000 |
| 5 | engine_idling | Engine running sounds | ~1,000 |
| 6 | gun_shot | Gunfire sounds | ~400 |
| 7 | jackhammer | Construction jackhammer | ~1,000 |
| 8 | siren | Emergency vehicle sirens | ~1,000 |
| 9 | street_music | Street performers, music | ~400 |

### Dataset Structure
```
UrbanSound8K/
├── audio/
│   ├── fold1/ (873 files)
│   ├── fold2/ (888 files)
│   ├── fold3/ (925 files)
│   ├── fold4/ (990 files)
│   ├── fold5/ (936 files)
│   ├── fold6/ (823 files)
│   ├── fold7/ (838 files)
│   ├── fold8/ (806 files)
│   ├── fold9/ (816 files)
│   └── fold10/ (837 files)
└── metadata/
    └── UrbanSound8K.csv
```

## 🚀 Current Implementation

### Features Used
- **MFCC (Mel-Frequency Cepstral Coefficients)**: 40 coefficients
- **Audio Length**: Padded/truncated to 174 time steps
- **Input Shape**: (40, 174, 1) - 4D tensor for CNN

### Model Architecture
```
CNN Architecture:
├── Conv2D(32, 3x3) + ReLU + MaxPool2D(2x2)
├── Conv2D(64, 3x3) + ReLU + MaxPool2D(2x2)
├── Conv2D(128, 3x3) + ReLU + MaxPool2D(2x2)
├── Conv2D(64, 3x3) + ReLU + MaxPool2D(2x2)
├── Flatten()
├── Dense(512) + ReLU + Dropout(0.5)
└── Dense(10) + Softmax
```

### Performance Metrics
- **Current Accuracy**: 60-70%
- **Training Epochs**: 50
- **Batch Size**: 32
- **Optimizer**: Adam
- **Loss Function**: Categorical Crossentropy

## 🔧 Installation & Setup

### Prerequisites
```bash
Python 3.8+
TensorFlow 2.x
librosa
scikit-learn
pandas
numpy
matplotlib
tqdm
resampy
```

### Quick Start
1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Download the UrbanSound8K dataset from Kaggle
4. Extract to `UrbanSound8K/` folder
5. Run the Jupyter notebook: `jupyter notebook AudioClassification.ipynb`

## 📈 Future Improvements

### 1. Enhanced Feature Extraction
- **Mel-Spectrograms**: Convert audio to 2D mel-spectrogram images
- **Spectral Centroid**: Measure brightness of sound
- **Spectral Rolloff**: Frequency below which 85% of energy is contained
- **Spectral Bandwidth**: Measure of spectral shape
- **Zero Crossing Rate**: Measure of noisiness
- **Chroma Features**: Harmonic content analysis
- **Tonnetz**: Harmonic progression analysis

### 2. Advanced Audio Features
```python
# Example of enhanced feature extraction
def extract_enhanced_features(audio, sr):
    # Mel-spectrogram
    mel_spec = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    
    # Spectral features
    spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=sr)
    spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)
    spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)
    
    # Temporal features
    zero_crossing_rate = librosa.feature.zero_crossing_rate(audio)
    
    # Chroma features
    chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
    
    return {
        'mel_spectrogram': mel_spec_db,
        'spectral_centroids': spectral_centroids,
        'spectral_rolloff': spectral_rolloff,
        'spectral_bandwidth': spectral_bandwidth,
        'zero_crossing_rate': zero_crossing_rate,
        'chroma': chroma
    }
```

### 3. Model Improvements
- **Transfer Learning**: Use pre-trained models (ResNet, EfficientNet)
- **Attention Mechanisms**: Self-attention for temporal dependencies
- **Data Augmentation**: Pitch shift, time stretch, noise injection
- **Ensemble Methods**: Combine multiple models
- **Hyperparameter Tuning**: Grid search, Bayesian optimization

### 4. Advanced Architectures
- **ResNet**: Residual connections for deeper networks
- **EfficientNet**: Compound scaling for optimal performance
- **Transformer**: Self-attention for sequence modeling
- **LSTM/GRU**: Temporal sequence modeling
- **Hybrid Models**: CNN + RNN combinations

### 5. Data Augmentation Techniques
```python
def augment_audio(audio, sr):
    # Pitch shift
    audio_pitch = librosa.effects.pitch_shift(audio, sr=sr, n_steps=2)
    
    # Time stretch
    audio_stretch = librosa.effects.time_stretch(audio, rate=1.2)
    
    # Add noise
    noise = np.random.normal(0, 0.01, len(audio))
    audio_noise = audio + noise
    
    return [audio_pitch, audio_stretch, audio_noise]
```

## 📊 Expected Performance Improvements

| Feature Enhancement | Expected Accuracy Gain |
|-------------------|----------------------|
| Mel-Spectrograms | +10-15% |
| Spectral Features | +5-8% |
| Data Augmentation | +8-12% |
| Transfer Learning | +15-20% |
| Ensemble Methods | +5-10% |
| **Total Expected** | **+43-65%** |

## 🎵 Audio Analysis Examples

The project includes visualization of:
- **Waveform Analysis**: Time-domain audio representation
- **Mel-Spectrograms**: Frequency-time representation
- **MFCC Features**: Compact audio representation
- **Class Distribution**: Dataset balance analysis

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Feature engineering
- Model architectures
- Data augmentation
- Performance optimization
- Documentation

## 📚 References

1. [UrbanSound8K Dataset Paper](https://arxiv.org/abs/1505.00253)
2. [Librosa Documentation](https://librosa.org/)
3. [Audio Feature Extraction Guide](https://towardsdatascience.com/audio-feature-extraction-using-python-7056472f0222)
4. [Mel-Spectrogram Tutorial](https://www.kaggle.com/code/andrewmvd/audio-and-mel-spectrogram-features)

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- UrbanSound8K dataset creators
- Librosa development team
- TensorFlow community
- Kaggle community

---

**Note**: The audio files are not included in this repository due to size constraints. Please download the dataset from the provided Kaggle link and place it in the `UrbanSound8K/` directory.
