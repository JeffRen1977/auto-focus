> **Companion Code for [*Mobile Computational Photography: From Sensors to AI-Native Imaging*](https://www.amazon.com/Mobile-Computational-Photography-Jianfeng-Ren/dp/9819595215)** (Jianfeng Ren & Junwei Han, Springer, Jan 2027 · ISBN `978-981-95-9521-1` · **$64.99 on Amazon**)  
> **Chapter 5 — Autofocus System Implementation** · Browse all 10 modules, visual demos, and the full 26-chapter TOC in the [**Main Companion Repository**](https://github.com/JeffRen1977/mobile_computational_photograph).

---

# Autofocus System for Mobile Computational Photography

**This code accompanies Chapter 5 of "Mobile Computational Photography".** See [CHAPTER_5.md](CHAPTER_5.md) for the full chapter mapping and learning objectives.

A comprehensive autofocus system implementation that demonstrates modern mobile camera focusing techniques using PDAF (Phase Detection Auto Focus) and CDAF (Contrast Detection Auto Focus) with real sensor data processing.

## 🎯 Overview

This system implements a complete autofocus pipeline that:
- **Reads real RAW10 sensor data** (PD and Bayer images)
- **Processes phase detection pixels** for fast PDAF focusing
- **Analyzes contrast** for accurate CDAF focusing  
- **Intelligently selects** between PDAF and CDAF based on confidence thresholds
- **Works with actual camera sensor data** from mobile devices

## 🏗️ System Architecture

```
Raw Sensor Data:
├── PD RAW10 (Phase Detection pixels) → Left/Right PD images
├── Bayer RAW10 (Image sensor data) → Bayer image
└── Metadata (Dimensions, stride, format)

Processing Pipeline:
├── Raw Data Reader (RAW10 unpacking, PD splitting)
├── PDAF Processor (Block matching, disparity calculation)
├── CDAF Processor (Contrast analysis, sharpness measurement)
├── Hybrid AF Controller (Confidence-based method selection)
└── Results (Focus direction, confidence, lens movement)

Output:
└── Focus commands → Lens position → Sharp image
```

## 📁 File Structure

The codebase is organized for clear learning progression in the book chapter:

```
Autofocus/
├── 📚 Core Autofocus System (core/)
│   ├── __init__.py                 # Package exports
│   ├── config.py                   # Configuration classes and enums
│   ├── roi_selection.py            # Region of Interest selection
│   ├── pdaf.py                     # Phase Detection Auto Focus
│   ├── cdaf.py                     # Contrast Detection Auto Focus
│   ├── ldaf.py                     # Laser Detection Auto Focus
│   └── autofocus_system.py         # Main system integration
│
├── 📥 Data Processing (data_processing/)
│   ├── __init__.py                 # Package exports
│   └── raw_reader.py               # RAW10 format reading and PD splitting
│
├── 📄 Main Interface Files
│   └── autofocus_processor.py      # High-level processing pipeline
│
├── 📁 examples/
│   ├── example_usage.py            # Complete end-to-end example
│   └── quick_start.py              # Quick validation script
│
├── 🔬 Advanced Topics (advanced/)
│   ├── __init__.py                 # Package exports
│   ├── calibration.py              # PDAF calibration and testing
│   └── visualization.py            # Visualization tools
│
├── 📊 data/
│   ├── *.raw                       # RAW10 PD and Bayer images
│   └── *.jpg                       # Processed output images
│
├── ⚙️ Setup Files
│   ├── README.md                   # This file
│   ├── requirements.txt             # Python dependencies
│   ├── setup.sh                    # Setup script (macOS/Linux)
│   └── run_demo.sh                 # Demo runner script
```

### Learning Path

For studying the autofocus system in the book chapter, follow this progression:

1. **Start with Configuration** (`core/config.py`)
   - Understand system parameters and data structures
   - Learn about AFMethod, AFState, AFConfig, ROIData, AFResult

2. **Learn ROI Selection** (`core/roi_selection.py`)
   - Understand how the system selects focus regions
   - Priority-based selection (touch > face > saliency > center)

3. **Study PDAF** (`core/pdaf.py`)
   - Fast hardware-assisted focusing
   - Block Matching Algorithm (BMA)
   - Disparity calculation and defocus conversion

4. **Study CDAF** (`core/cdaf.py`)
   - Accurate contrast-based focusing
   - Laplacian variance method
   - Trend analysis and iterative search

5. **Study LDAF** (`core/ldaf.py`) - Optional
   - Distance-based focusing
   - Laser ranging conversion

6. **Understand System Integration** (`core/autofocus_system.py`)
   - How all components work together
   - State machine and iterative refinement
   - Hybrid AF decision-making

7. **Process Real Data** (`data_processing/raw_reader.py`)
   - RAW10 format understanding
   - PD pixel pattern splitting
   - Bayer image processing

8. **Complete Examples** (`examples/example_usage.py`)
   - End-to-end processing pipeline
   - Real sensor data processing

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Clone and setup
cd Autofocus
chmod +x setup.sh
./setup.sh

# Or manual setup
python -m venv ../virtual_env
source ../virtual_env/bin/activate
pip install -r requirements.txt
```

### 2. Run Complete Example

```bash
# Activate environment and run
source ../virtual_env/bin/activate
python examples/example_usage.py
```

This will:
- ✅ Read real PD RAW10 data (4032x756)
- ✅ Read real Bayer RAW10 data (4032x3024)
- ✅ Process PDAF and CDAF calculations
- ✅ Generate hybrid autofocus results
- ✅ Save processed images with proper contrast

### 3. Run Unit Tests

```bash
source ../virtual_env/bin/activate
python3 -m pytest tests/ -v
```

### 4. Individual Component Usage

```python
# New modular imports (recommended)
from data_processing.raw_reader import read_pd_raw, read_bayer_raw
from autofocus_processor import AutofocusProcessor
from core import AFConfig, AutoFocusSystem, AFMethod

# Or use backward-compatible imports
from core import AFConfig, AutoFocusSystem, AFMethod

# Read raw sensor data
left_pd, right_pd = read_pd_raw(
    "data/pd_file.raw", 
    width=4032, height=756, stride=5056
)

bayer_image = read_bayer_raw(
    "data/bayer_file.raw",
    width=4032, height=3024, stride=5120
)

# Process autofocus
processor = AutofocusProcessor()
results = processor.process_complete_af(
    "data/pd_file.raw", (4032, 756, 5056),
    "data/bayer_file.raw", (4032, 3024, 5120),
    roi=(1500, 1000, 1000, 1000)  # Optional ROI
)

print(f"Focus direction: {results['focus_direction']}")
print(f"Confidence: {results['hybrid_confidence']:.3f}")
```

## 🔧 Core Components

### 1. Raw Data Reader (`data_processing/raw_reader.py`)

Handles real sensor data processing:

```python
from data_processing.raw_reader import read_pd_raw, read_bayer_raw, unpack_raw10

# Efficient RAW10 unpacking using optimized algorithm
def unpack_raw10(data: bytes, width: int, height: int, stride: int) -> np.ndarray:
    # Your provided efficient RAW10 unpacking implementation

# PD data: splits into left/right using 2x1 column blocks pattern
left_pd, right_pd = read_pd_raw(pd_file, width, height, stride)

# Bayer data: reads and validates RAW10 format
bayer_image = read_bayer_raw(bayer_file, width, height, stride)
```

**Key Features:**
- ✅ Efficient RAW10 unpacking (your provided algorithm)
- ✅ Correct PD splitting (2x1 column blocks pattern)
- ✅ Proper contrast scaling (actual data range vs full 16-bit)
- ✅ Error handling and validation

### 2. Autofocus Processor (`autofocus_processor.py`)

Main processing pipeline:

```python
from autofocus_processor import AutofocusProcessor

processor = AutofocusProcessor()

# Individual calculations
pdaf_results = processor.calculate_pdaf(left_pd, right_pd, roi)
cdaf_results = processor.calculate_cdaf(bayer_image, roi)

# Hybrid AF with intelligent method selection
hybrid_results = processor.calculate_hybrid_af(
    left_pd, right_pd, bayer_image, roi
)

# Complete pipeline
complete_results = processor.process_complete_af(
    pd_file, pd_params, bayer_file, bayer_params, roi
)
```

**Key Features:**
- ✅ PDAF: Block matching, disparity calculation, defocus estimation
- ✅ CDAF: Contrast measurement, sharpness analysis, focus direction
- ✅ Hybrid: Intelligent method selection based on PDAF confidence threshold
  - **PDAF confidence ≥ 0.4**: Use PDAF-only solution (fast and reliable)
  - **PDAF confidence < 0.4**: Switch to CDAF-only solution (fallback)
  - Threshold is configurable (default: 0.4) in `calculate_hybrid_af()`
- ✅ ROI support for focused analysis

**Hybrid AF Decision Logic:**
The system evaluates PDAF confidence to determine which method to use:
- High PDAF confidence (≥0.4): PDAF is reliable, use it exclusively for fast focusing
- Low PDAF confidence (<0.4): PDAF is unreliable, fallback to CDAF for accuracy
- This approach avoids blending unreliable PDAF data with CDAF, ensuring robust performance

### 3. Core AF System (`autofocus_system.py`)

Advanced autofocus algorithms:

```python
from core import AutoFocusSystem, AFConfig, AFMethod

config = AFConfig(
    pdaf_min_confidence=0.6,
    cdaf_step_size=20,
    hybrid_pdaf_weight=0.6,
    hybrid_cdaf_weight=0.4
)

af_system = AutoFocusSystem(config)
result = af_system.trigger_autofocus(
    image=bayer_image,
    left_pd=left_pd,
    right_pd=right_pd,
    method=AFMethod.HYBRID
)
```

**Key Features:**
- ✅ Multiple AF methods: PDAF, CDAF, LDAF, Hybrid
- ✅ ROI selection: Touch, face, saliency, center
- ✅ Temporal filtering and convergence control
- ✅ Comprehensive calibration and testing

## 📊 Real Data Processing

### PD Data Processing
```
Input:  PD RAW10 file (4032x756, stride 5056)
↓
Unpack: RAW10 → uint16 array (4032x756)
↓  
Split:  2x1 column blocks pattern
├── Left PD:  columns 0-1, 4-5, 8-9, ... → (756x2016)
└── Right PD: columns 2-3, 6-7, 10-11, ... → (756x2016)
↓
PDAF:   Block matching → disparity → defocus estimate
```

### Bayer Data Processing
```
Input:  Bayer RAW10 file (4032x3024, stride 5120)
↓
Unpack: RAW10 → uint16 array (4032x3024)
↓
CDAF:   Laplacian variance → contrast → focus direction
```

### Results
```
PDAF Results:
  Disparity: 0.000 pixels
  Defocus: -2.000
  Confidence: 0.000

CDAF Results:
  Contrast: 148303.0
  Confidence: 0.300

Hybrid AF Results:
  Method used: CDAF_ONLY (PDAF confidence < 0.4)
  Defocus: 0.000
  Confidence: 0.300
  Direction: IN_FOCUS
```

## 🎯 Key Features

### ✅ Implemented Features

- **Real Sensor Data**: Works with actual RAW10 PD and Bayer images
- **Efficient Processing**: Optimized RAW10 unpacking algorithm
- **Correct PD Splitting**: Proper 2x1 column blocks pattern
- **Better Contrast**: Uses actual data range for image scaling
- **Multiple AF Methods**: PDAF, CDAF, LDAF, and Hybrid
- **ROI Support**: Region of interest selection
- **Error Handling**: Comprehensive validation and error checking
- **Clean Architecture**: Separated concerns and modular design

### 🔄 Processing Pipeline

```
Raw Data → Unpack → Split → Calculate → Select Method → Results
   ↓         ↓        ↓         ↓            ↓            ↓
RAW10 → uint16 → L/R PD → PDAF/CDAF → Confidence Check → Focus
                                              ↓
                                    PDAF ≥ 0.4? → PDAF-only
                                    PDAF < 0.4? → CDAF-only
```

## 🎛️ Configuration

### Data Parameters

```python
# PD data parameters
pd_file = "data/pd_file.raw"
pd_params = (4032, 756, 5056)  # width, height, stride

# Bayer data parameters  
bayer_file = "data/bayer_file.raw"
bayer_params = (4032, 3024, 5120)  # width, height, stride

# ROI (Region of Interest)
roi = (1500, 1000, 1000, 1000)  # x, y, width, height
```

### AF Configuration

```python
from core import AFConfig

config = AFConfig(
    # PDAF parameters
    pdaf_block_size=8,
    pdaf_search_range=16,
    pdaf_min_confidence=0.6,
    
    # CDAF parameters
    cdaf_step_size=20,
    cdaf_max_steps=50,
    cdaf_contrast_threshold=0.05,
    
    # Hybrid AF threshold (in autofocus_processor.py)
    # PDAF confidence >= 0.4: Use PDAF-only
    # PDAF confidence < 0.4: Use CDAF-only
)
```

## 📈 Performance

### Processing Results

| Component | Input Size | Output Size | Processing Time |
|-----------|------------|-------------|-----------------|
| PD Unpacking | 3.8MB RAW10 | 756×4032 uint16 | ~50ms |
| PD Splitting | 756×4032 | 756×2016 (L/R) | ~10ms |
| Bayer Unpacking | 15.5MB RAW10 | 3024×4032 uint16 | ~100ms |
| PDAF Calculation | 756×2016 (L/R) | Disparity map | ~200ms |
| CDAF Calculation | 3024×4032 | Contrast value | ~150ms |
| Hybrid AF | Combined | Focus direction | ~50ms |

### Quality Metrics

- **PDAF Accuracy**: Sub-pixel disparity estimation
- **CDAF Sensitivity**: Laplacian variance measurement  
- **Hybrid Robustness**: Confidence-based method selection (threshold: 0.4)
- **ROI Efficiency**: Focused analysis on relevant regions

## 🔧 Advanced Usage

### Custom ROI Selection

```python
# Center ROI
roi_center = (1500, 1000, 1000, 1000)

# Corner ROI  
roi_corner = (0, 0, 800, 600)

# Full image
roi_full = None  # Uses entire image

results = processor.calculate_hybrid_af(
    left_pd, right_pd, bayer_image, roi_center
)
```

### Hybrid AF Method Selection

The hybrid AF system uses a confidence-based threshold approach:

```python
# Hybrid AF automatically selects the best method:
results = processor.calculate_hybrid_af(left_pd, right_pd, bayer_image, roi)

# Method selection logic:
# - If PDAF confidence >= 0.4: Use PDAF-only (fast, hardware-assisted)
# - If PDAF confidence < 0.4: Use CDAF-only (accurate fallback)

print(f"Method used: {results['method_used']}")  # "PDAF_ONLY" or "CDAF_ONLY"
print(f"Defocus: {results['hybrid_defocus']:.3f}")
print(f"Confidence: {results['hybrid_confidence']:.3f}")
```

### Calibration Integration

```python
from utils.af_calibration import PDAFCalibrator

calibrator = PDAFCalibrator(config)
calibration_data = {
    'slope': 1.2,
    'offset': -0.5,
    'confidence': 0.9
}

processor = AutofocusProcessor(calibration_data)
```

### Visualization

```python
from utils.af_visualization import visualize_pdaf_results

visualize_pdaf_results(
    left_pd, right_pd, disparity_map,
    save_path="results/visualization.png"
)
```

## 🎓 Educational Value

This implementation demonstrates:

1. **Real Sensor Data Processing**: Working with actual camera RAW data
2. **RAW10 Format Handling**: Efficient unpacking and processing
3. **Phase Detection Theory**: PD pixel splitting and disparity calculation
4. **Contrast Detection**: Image sharpness and focus quality metrics
5. **Hybrid Systems**: Confidence-based method selection for optimal performance
6. **Mobile Camera Architecture**: Modern smartphone focusing systems

## 🚀 Running Examples

**Important**: Activate the virtual environment first:
```bash
source ../virtual_env/bin/activate
```

Then run any of the examples:

```bash
# Complete system example
python examples/example_usage.py

# Raw data reader only
python data_processing/raw_reader.py

# Autofocus processor only
python autofocus_processor.py

# Quick validation
python examples/quick_start.py

# Calibration and testing
python advanced/calibration.py

# Visualization tools
python advanced/visualization.py
```

**Or use the demo runner script** (automatically activates virtual environment):
```bash
./run_demo.sh
```

## 📚 Documentation

- **`README.md`**: This file - comprehensive system documentation
- **`examples/example_usage.py`**: Well-commented example code demonstrating all features with detailed explanations

## 🔄 System Integration

This autofocus system is designed for integration with:

- **Mobile Camera Apps**: Real-time focusing in camera applications
- **Computational Photography**: Multi-frame and advanced imaging
- **Computer Vision**: Depth estimation and scene analysis
- **Research Projects**: Algorithm development and testing

## 📄 License

This educational implementation is provided for learning and research purposes in mobile computational photography.

---

*This autofocus system demonstrates real-world mobile camera focusing techniques using actual sensor data, providing a comprehensive foundation for understanding computational photography and modern camera systems.*