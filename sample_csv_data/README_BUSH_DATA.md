# Bush Characteristic Data Extraction

## Overview

This directory contains extracted and processed bush characteristic data from the Excel file `★BUSH_characteristic_history.xlsx`. The data has been cleaned, organized, and split into two comprehensive CSV files for analysis.

## Files Created

### 1. `11_bush_stiffness_data.csv`
**Static and Dynamic Stiffness Test Results**

- **Records:** 56 rows
- **Columns:** 19
- **Size:** 7.8 KB

#### Column Descriptions:
| Column | Description |
|--------|-------------|
| Bush_Name | Type of bush: Spring link, Camber, Track rod, FLCA FR, Tie blade |
| Test_Type | Static or Dynamic test method |
| Direction | X/Y dir., Z dir., X dir., or Y dir. |
| Measurement_Type | "Stiffness" for dynamic tests, empty for static |
| Spec | Specification string (e.g., "15800N/mm±15%") |
| Target_Value | Numeric target extracted from spec |
| Tolerance_Percent | Tolerance percentage from spec |
| Sample_1, Sample_2, Sample_3 | Individual test sample measurements |
| KD_Min, KD_Max, KD_Ave | Statistical values for baseline (KD) |
| LP_High, LP_Normal, LP_Low | LP variant performance levels |
| LP_Min, LP_Max, LP_Ave | Statistical values for LP variants |

#### Data Characteristics:
- 5 bush types: Spring link bush, Camber bush, Track rod bush, FLCA FR bush, Tie blade bush
- 2 test types: Static (28 records) and Dynamic (28 records)
- 4 direction types: X/Y, Z, X, Y
- Sample data: Multiple samples per test condition (typically 3)
- Spec coverage: 28/56 records have spec targets

### 2. `12_bush_performance_comparison.csv`
**Performance Gap Analysis (Baseline vs Variants)**

- **Records:** 33 rows
- **Columns:** 9
- **Size:** 3.8 KB

#### Column Descriptions:
| Column | Description |
|--------|-------------|
| Bush_Name | Bush type being compared |
| Metric | Performance metric (e.g., "Static X/Y dir.", "Kd/Ks ratio Z dir.") |
| KD_Baseline | Baseline (standard) performance value |
| LP_1st | Performance of 1st LP variant |
| Gap_Percent_1st | Gap ratio (1.0 = baseline, <1.0 = lower, >1.0 = higher) |
| LP_2nd | Performance of 2nd LP variant |
| Gap_Percent_2nd | Gap ratio for 2nd variant |
| LP_3rd | Performance of 3rd LP variant |
| Gap_Percent_3rd | Gap ratio for 3rd variant |

#### Data Characteristics:
- 5 bush types with multiple metrics each
- LP-1st: 18 comparisons available
- LP-2nd: 24 comparisons available
- LP-3rd: 33 comparisons available (all records)
- Gap analysis: Ratio-based (1.0 = baseline performance)

### 3. `EXTRACTION_SUMMARY.txt`
**Detailed Extraction Report**

Comprehensive documentation including:
- Data dictionary
- Source sheet analysis
- Bush type coverage
- Data quality notes
- Usage examples

### 4. `README_BUSH_DATA.md` (this file)
**Documentation and Usage Guide**

## Data Quality

### Completeness
- ✓ All 5 bush types fully captured
- ✓ Static and Dynamic tests included
- ✓ Specifications extracted with 100% success
- ✓ Sample measurements preserved
- ✓ Performance gaps calculated correctly

### Data Integrity
- 56/56 characteristic records have KD_Ave values
- 52/56 characteristic records have LP_Ave values
- 33/33 performance records have KD_Baseline values
- No data loss during extraction
- Consistent formatting

### Validation
- Bush names standardized
- Numeric values properly converted
- Missing values represented as NaN
- Gap percentages verified
- File encoding: UTF-8

## Key Statistics

### Stiffness Data (11_bush_stiffness_data.csv)

**Stiffness Value Ranges (KD_Ave):**
- Minimum: 0.00 N/mm
- Maximum: 64,423.00 N/mm
- Mean: 11,688.73 N/mm
- Median: 1,315.38 N/mm
- Standard Dev: 17,267.35 N/mm

**Target Specifications:**
- Spring link: 15800 N/mm (±15%) for X/Y, 480 N/mm for Z
- Camber bush: 24500 N/mm (±15%) for X/Y, 530 N/mm for Z
- Track rod: 19000 N/mm (±15%) for X/Y, 500 N/mm for Z
- FLCA FR: 17000 N/mm (±15%) for X/Y, 1400 N/mm for Z
- Tie blade: 250 N/mm (X), 600 N/mm (Y), 90 N/mm (Z)

### Performance Comparison (12_bush_performance_comparison.csv)

**Gap Analysis (LP-2nd variant):**
- Mean gap: 1.1358 (+13.6% above baseline)
- Range: 0.8852 to 1.6692
- 24 out of 33 comparisons available

**Bush Performance on LP-2nd:**
- Camber bush: +25.0% (1.2496)
- Spring link: +25.1% (1.2509)
- FLCA FR: +5.5% (1.0552)
- Track rod: -1.3% (0.9873)

**Performance Characteristics:**
- LP-1st: Most conservative (mean -15.7% vs baseline)
- LP-3rd: Most balanced (mean +3.8% vs baseline)
- Static tests generally lower gap than dynamic
- Dynamic tests show greater variance

## Usage Examples

### Load and Inspect Data

```python
import pandas as pd

# Load stiffness data
df_stiffness = pd.read_csv('11_bush_stiffness_data.csv')

# Load performance data
df_performance = pd.read_csv('12_bush_performance_comparison.csv')

# View first few records
print(df_stiffness.head())
print(df_performance.head())
```

### Filter by Bush Type

```python
# Get all Spring link bush data
spring_data = df_stiffness[df_stiffness['Bush_Name'] == 'Spring link bush']

# Get Camber bush dynamic tests
camber_dynamic = df_stiffness[
    (df_stiffness['Bush_Name'] == 'Camber bush') & 
    (df_stiffness['Test_Type'] == 'Dynamic')
]
```

### Analyze Performance Gaps

```python
# Find best performers (closest to baseline)
df_performance['avg_gap'] = df_performance[
    ['Gap_Percent_1st', 'Gap_Percent_2nd', 'Gap_Percent_3rd']
].mean(axis=1)

best_performers = df_performance.nsmallest(5, 'avg_gap')

# Compare static vs dynamic performance
static_gap = df_performance[
    df_performance['Metric'].str.contains('Static')
]['Gap_Percent_2nd'].mean()

dynamic_gap = df_performance[
    df_performance['Metric'].str.contains('Dynamic')
]['Gap_Percent_2nd'].mean()
```

### Specification Compliance

```python
# Check which bushes meet target specifications
compliant = df_stiffness[
    df_stiffness['KD_Ave'].between(
        df_stiffness['Target_Value'] * 0.85,
        df_stiffness['Target_Value'] * 1.15
    )
]
```

## Analysis Recommendations

1. **Performance Ranking**: Identify best LP variant based on gap percentages
2. **Direction Analysis**: Compare performance across X/Y and Z directions
3. **Test Method Comparison**: Analyze static vs dynamic performance differences
4. **Specification Compliance**: Verify all bushes meet target specifications
5. **Variant Selection**: Choose optimal LP variant for each bush type
6. **Statistical Analysis**: Calculate confidence intervals and significance tests
7. **Visualization**: Create radar/spider charts for performance comparison

## Source Data

- **Source File**: ★BUSH_characteristic_history.xlsx
- **Sheets Processed**: 
  - "Characteristic" (stiffness test results)
  - "Spider Chart" (gap analysis)
- **Extraction Date**: 2024
- **Bush Types**: 5
- **Total Records**: 89 (56 + 33)

## Related Files

- `EXTRACTION_SUMMARY.txt` - Detailed technical report
- `★BUSH_characteristic_history.xlsx` - Original source file

## Questions or Issues?

For detailed information about the extraction process, see `EXTRACTION_SUMMARY.txt`.

For data structure and column definitions, refer to the column descriptions above.

---

**File Format**: CSV (UTF-8)  
**Last Updated**: 2024  
**Data Extraction**: Python with pandas
