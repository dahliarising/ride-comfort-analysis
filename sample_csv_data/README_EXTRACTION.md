# Aurora DT Suspension & Chassis Configuration Data Extraction

## Overview
Successfully extracted suspension configuration and chassis geometry data from the Aurora DT Check Request Excel file (LAS DT_Aurora DT Check request_20240923.xlsx).

## Source File
- **File**: `/sessions/stoic-sleepy-bardeen/mnt/data/LAS DT_Aurora DT Check request_20240923.xlsx`
- **Sheets Used**: 5 (Chassis Geometry & Posture, Topology_AR1+AR2, GF85, GF83, GF88)

## Output Files Generated

### 1. 13_chassis_geometry.csv
**Purpose**: Chassis dimensions, geometry specifications, and vehicle posture data

**File Info**:
- Records: 167 rows
- Columns: Parameter, Value, Unit, Variant
- Tire Variants: 215/65 R16, 215/60 R17, 215/55 R18

**Key Data Extracted**:
- Tire specifications (diameter, pressure, stiffness)
- Wheel tread measurements (front and rear)
- Vehicle dimensions (wheelbase, overhang, height)
- Steering geometry (caster angle, kingpin offset, scrub radius)
- Suspension travel limits (bound/rebound)
- Wheel alignment parameters (H1, H2, Zk1, Zk2)

**Example Records**:
```
FR Tire Pressure (bar): 2.6 bar (215/65 R16), 2.3 bar (215/60 R17), 2.3 bar (215/55 R18)
FR RSC in Free (mm): 343.19 mm (R16), 345.155 mm (R17), 347.12 mm (R18)
Wheel Base (mm): 2647 mm (all variants)
Caster angle - CAR Line: 6.71° (all variants)
Front BOUND: 90 mm (all variants)
Front REBOUND: 107 mm (all variants)
```

---

### 2. 14_suspension_topology.csv
**Purpose**: Suspension reference geometry and component coordinate mapping (AR1+AR2 variants)

**File Info**:
- Records: 34 rows
- Columns: Parameter, AR1_Value, AR2_Value, Unit
- Reference System: Parametric geometry codes for FEA/CAD integration

**Key Data Extracted**:
- Wheel center definitions (ET0 through ET55 offset points)
- Control arm mounting points (upper/lower/ball joints)
- Strut attachment points
- Spring/damper positioning
- Tie-rod attachment points
- Stabilizer bar connection points
- Instantaneous center calculations

**Example Records**:
```
Wheel Center ET0 (disc to rim): Code 11
Wheel Center ET50: Code 9
CV joint inner left: Code 22
Front lower control arm mounting: Code 3
Strut upper: Code 7
Coil spring upper: Code 58
Outer tie rod ball joint: Code 12
Stabilizer to Subframe Pivot: Code 61
```

---

### 3. 15_suspension_gf_specs.csv
**Purpose**: Detailed suspension component specifications and spring/damper data

**File Info**:
- Records: 33 rows
- Columns: Component, Location, Quantity, Specification, Variant
- Primary Variant: 4WD ICE

**Key Data Extracted**:
- Spring types and part numbers (KX11 series)
  - Front springs: Rebound (283mm), Design (181mm), Jounce (107mm)
  - Rear springs: Rebound (298mm), Design (229mm), Jounce (150mm)
  - Multiple variants: 2WD, 4WD, HEV, FLA options
  
- Anti-roll bar specifications
  - Front: 46.08 Ø27mm
  - Rear: 39 Ø23mm
  
- Shock absorber options (FKMA#17 for front 4WD/HEV)

- Design adjustments (DT variants):
  - AR1-10mm adjustment options
  - AR1-6.5mm adjustment options

**Spring Part Numbers Tracked**:
```
2WD: 88913 52934 (FR), 88913 52943 (RR)
4WD: 88913 52936 (FR), 88913 52945 (HEV)
FLA: 88907 58411 (2WD), 88907 58467 (HEV)
Plus 12+ additional variants for design tuning
```

---

### 4. 16_brake_specs.csv
**Purpose**: Brake system specifications and unsprung mass related components

**File Info**:
- Records: 9 rows
- Columns: Component, Location, Variant, Specification
- Variants: 2WD, 4WD, HEV

**Key Data Extracted**:
- Brake calipers:
  - 2WD Front: Ø322×28, D60 NAO
  - 4WD Front: Ø345×30, D60 NAO
  
- Brake boosters:
  - Standard: Vacuum booster 8/9 randem+27mm
  - Alternative: Ibooster + 25.4mm
  
- Brake discs:
  - 4WD FR: 345×30 (18")
  - 2WD FR: 322×28 (17")
  
- Wheel bearings:
  - 4WD FR: 6608134884 (Driven)
  - 2WD FR: 6608134884 (Driven)
  - RR: 6608134885 (Non-Driven) [4WD variant]

**Note**: Used for estimating unsprung mass and hub/bearing mass distribution

---

## Data Quality & Characteristics

### Coverage
- **Tire Variants**: Full coverage for 3 tire sizes
- **Powertrain Variants**: 2WD, 4WD, HEV options mapped
- **Suspension Variants**: Standard, FLA (Front Lower Arm?), DT (Design Tuning)

### Structure
- Clean parameter-value separation
- Consistent units across similar parameters
- Reference codes for CAD/FEA linkage
- Design iteration variants documented

### Gaps/Notes
- Topology sheet (14_suspension_topology.csv) has limited AR2 data (mostly AR1 values)
- Spring data includes both standard and design-tuned (DT) variants
- Brake specs focus on key components affecting unsprung mass

---

## Usage Examples

### Analyzing Tire Effects on Geometry
```python
import pandas as pd
df = pd.read_csv('13_chassis_geometry.csv')
tire_pressure = df[df['Parameter'] == 'FR Tire Pressure (bar)']
print(tire_pressure[['Variant', 'Value']])
```

### Extracting Spring Characteristics
```python
df = pd.read_csv('15_suspension_gf_specs.csv')
fr_springs = df[df['Component'].str.contains('FR Spring', case=False)]
print(fr_springs[['Component', 'Location', 'Specification']])
```

### Brake Mass Estimation
```python
df = pd.read_csv('16_brake_specs.csv')
calipers = df[df['Component'] == 'Caliper']
print(calipers[['Variant', 'Specification']])
```

---

## Data Integrity Validation

- Total records extracted: **243 rows** across 4 files
- Tire variants consistent across geometry sheet (3 variants × multiples = 167 rows)
- Component specifications mapped to variants
- Reference codes cross-referenced with topology sheet

---

## Generated By
Python data extraction script
Date: 2026-02-09

## Related Files
- /sessions/stoic-sleepy-bardeen/mnt/data/10_top_mount_specs.csv
- /sessions/stoic-sleepy-bardeen/mnt/data/11_bush_stiffness_data.csv
- /sessions/stoic-sleepy-bardeen/mnt/data/12_bush_performance_comparison.csv
