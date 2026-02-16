"""CSV 데이터 파서 - 실차 CSV → 해석 파이프라인 config"""
import csv, os, re
import numpy as np
from typing import Dict, Any

def _read_csv(fp):
    rows = []
    with open(fp, 'r', encoding='utf-8-sig') as f:
        for row in csv.reader(f):
            rows.append([c.strip() for c in row])
    return rows

def parse_hardpoints(fp):
    rows = _read_csv(fp)
    fr, rr = {}, {}
    for row in rows[1:]:
        if len(row) < 7: continue
        nm, desc, xs, ys, zs, _, pos = row[:7]
        if not xs or not ys or not zs: continue
        try: x,y,z = float(xs), abs(float(ys)), float(zs)
        except: continue
        d = fr if pos=='FR' else rr if pos=='RR' else None
        if d is not None: d[nm] = [x, y, z]
    # Front local (relative to WC_X)
    fwc = np.array(fr.get('K', [1713.3, 799.8, 447.1]))
    fx = fwc[0]
    def floc(k):
        if k in fr:
            p = np.array(fr[k])
            return [round(p[0]-fx,2), round(p[1],2), round(p[2],2)]
        return None
    front = {
        'LCA_front_inner': floc('A'), 'LCA_rear_inner': floc('B'),
        'LCA_outer': floc('E'), 'strut_upper': floc('F'),
        'strut_lower': floc('T'), 'tie_rod_inner': floc('L'),
        'tie_rod_outer': floc('H'), 'wheel_center': floc('K'),
    }
    if front['wheel_center']:
        front['contact_patch'] = [front['wheel_center'][0], front['wheel_center'][1], 0.0]
    # Rear local
    rwc = np.array(rr.get('K', [4533.0, 799.2, 428.1]))
    rx = rwc[0]
    def rloc(k):
        if k in rr:
            p = np.array(rr[k])
            return [round(p[0]-rx,2), round(p[1],2), round(p[2],2)]
        return None
    rear = {
        'trailing_arm_front_inner': rloc('B'), 'trailing_arm_outer': rloc('Er'),
        'lower_front_arm_inner': rloc('A'), 'lower_front_arm_outer': rloc('Ev'),
        'upper_arm_inner': rloc('C'), 'upper_arm_outer': rloc('F'),
        'tie_rod_inner': rloc('L'), 'tie_rod_outer': rloc('H'),
        'wheel_center': rloc('K'),
    }
    if rear['wheel_center']:
        rear['contact_patch'] = [rear['wheel_center'][0], rear['wheel_center'][1], 0.0]
    # 4th arm estimation (lower_rear from spring_link mirror)
    if rear['lower_front_arm_inner'] and rear['trailing_arm_front_inner']:
        lfi = np.array(rear['lower_front_arm_inner'])
        tai = np.array(rear['trailing_arm_front_inner'])
        lr_i = lfi.copy(); lr_i[0] = tai[0]; lr_i[2] = (lfi[2]+tai[2])/2
        rear['lower_rear_arm_inner'] = [round(v,2) for v in lr_i]
    if rear['lower_front_arm_outer'] and rear['trailing_arm_outer']:
        lfo = np.array(rear['lower_front_arm_outer'])
        tao = np.array(rear['trailing_arm_outer'])
        lr_o = lfo.copy(); lr_o[0] = tao[0]; lr_o[2] = (lfo[2]+tao[2])/2
        rear['lower_rear_arm_outer'] = [round(v,2) for v in lr_o]
    # Spring mount estimation
    if rear['trailing_arm_outer'] and rear['wheel_center']:
        tao = np.array(rear['trailing_arm_outer'])
        wc = np.array(rear['wheel_center'])
        rear['spring_lower'] = [round(tao[0],2), round((tao[1]+wc[1])/2,2), round(tao[2]+20,2)]
        rear['spring_upper'] = [round(tao[0],2), round((tao[1]+wc[1])/2,2), round(tao[2]+300,2)]
        rear['damper_lower'] = rear['spring_lower']
        rear['damper_upper'] = rear['spring_upper']
    return {'front': front, 'rear': rear, 'front_raw': fr, 'rear_raw': rr}

def parse_vehicle_layout(layout_fp, chassis_fp):
    v = {'wheelbase_mm':2820.0,'front_track_mm':1558.0,'rear_track_mm':1542.4,
         'total_mass_kg':1700.0,'front_axle_mass_kg':935.0,'rear_axle_mass_kg':765.0,
         'cg_height_mm':560.0,'Ixx_roll_kg_m2':700.0,'Iyy_pitch_kg_m2':2800.0,
         'front_tire_radius_mm':330.5,'rear_tire_radius_mm':335.9,
         'front_tire_stiffness_N_per_mm':250.0,'rear_tire_stiffness_N_per_mm':230.0}
    if os.path.exists(layout_fp):
        for row in _read_csv(layout_fp)[1:]:
            if len(row)<10: continue
            if 'ICE' in row[0] and '50 R19' in row[1]:
                try:
                    if row[3] and row[8]:
                        v['wheelbase_mm'] = float(row[8]) - float(row[3])
                except: pass
    if os.path.exists(chassis_fp):
        for row in _read_csv(chassis_fp):
            if len(row)<2: continue
            p, val = row[0], row[1]
            var = row[3] if len(row)>3 else ''
            try: vf = float(val)
            except: continue
            if 'Wheel Base' in p: v['wheelbase_mm'] = vf
            elif 'FR tread @K' in p and 'wheel center' in p: v['front_track_mm'] = vf
            elif 'RR tread @K' in p and 'wheel center' in p: v['rear_track_mm'] = vf
            elif 'Tire radius @MVODM(FR)' == p and '55 R18' in var: v['front_tire_radius_mm'] = vf
            elif 'Tire radius @MVODM(RR)' == p and '55 R18' in var: v['rear_tire_radius_mm'] = vf
            elif 'FR Tire stiffness' in p and '55 R18' in var and vf!=0:
                v['front_tire_stiffness_N_per_mm'] = 9.81/abs(vf)
            elif 'RR Tire stiffness' in p and '55 R18' in var and vf!=0:
                v['rear_tire_stiffness_N_per_mm'] = 9.81/abs(vf)
    v['cg_to_front_axle_mm'] = v['wheelbase_mm']*0.45
    v['cg_to_rear_axle_mm'] = v['wheelbase_mm']*0.55
    return v

def parse_spring_specs(fp):
    sp = {'front':{}, 'rear':{}}
    for row in _read_csv(fp)[1:]:
        if len(row)<3: continue
        k = 'front' if row[0]=='FR' else 'rear' if row[0]=='RR' else None
        if not k: continue
        try: vf = float(row[2])
        except: continue
        if row[1]=='Spring rate': sp[k]['rate_N_per_mm'] = vf
        elif row[1]=='Free height': sp[k]['free_height_mm'] = vf
        elif row[1]=='Design height': sp[k]['design_height_mm'] = vf
        elif row[1] in ('Design load','L load'): sp[k]['design_load_N'] = vf
        elif row[1]=='L rebound': sp[k]['rebound_length_mm'] = vf
        elif row[1]=='L choc': sp[k]['bump_length_mm'] = vf
    return sp

def parse_damper_specs(fp):
    dm = {'front':{'rebound':{},'compression':{}},'rear':{'rebound':{},'compression':{}}}
    for row in _read_csv(fp)[1:]:
        if len(row)<3: continue
        k = 'front' if row[0]=='FR' else 'rear' if row[0]=='RR' else None
        if not k: continue
        m = re.match(r'Reb\.\s*([\d.]+)m/s', row[1])
        if m:
            try: dm[k]['rebound'][float(m.group(1))] = float(row[2])
            except: pass
            continue
        m = re.match(r'Comp\.\s*([\d.]+)m/s', row[1])
        if m:
            try: dm[k]['compression'][float(m.group(1))] = float(row[2])
            except: pass
    for k in ['front','rear']:
        r01 = dm[k]['rebound'].get(0.1, 400)
        c01 = dm[k]['compression'].get(0.1, 300)
        dm[k]['rebound_Ns_per_mm'] = r01/0.1/1000
        dm[k]['compression_Ns_per_mm'] = c01/0.1/1000
    return dm

def parse_stabilizer_specs(fp):
    arb = {'front':{},'rear':{}}
    for row in _read_csv(fp)[1:]:
        if len(row)<3: continue
        k = 'front' if row[0]=='FR' else 'rear' if row[0]=='RR' else None
        if not k: continue
        if row[1]=='Spring rate':
            try: arb[k]['rate_N_per_mm'] = float(row[2])
            except: pass
    return arb

def parse_bush_stiffness(fp):
    bushes = {}
    for row in _read_csv(fp)[1:]:
        if len(row)<13: continue
        nm, tt, dr, kd = row[0].strip(), row[1].strip(), row[2].strip(), row[12]
        if not nm or not kd: continue
        try: val = float(kd)
        except: continue
        if val <= 0: continue
        if nm not in bushes: bushes[nm] = {}
        key = f"{tt}_{dr}"
        if key not in bushes[nm]: bushes[nm][key] = val
    return bushes

def build_analysis_config(csv_dir):
    """CSV → (front_config, rear_config, vehicle_config)"""
    d = csv_dir
    hp = parse_hardpoints(os.path.join(d, '01_suspension_hardpoints.csv'))
    veh = parse_vehicle_layout(os.path.join(d, '02_vehicle_layout.csv'), os.path.join(d, '13_chassis_geometry.csv'))
    springs = parse_spring_specs(os.path.join(d, '03_spring_specs.csv'))
    dampers = parse_damper_specs(os.path.join(d, '04_damper_specs.csv'))
    arb = parse_stabilizer_specs(os.path.join(d, '05_stabilizer_bar_specs.csv'))
    bush = parse_bush_stiffness(os.path.join(d, '11_bush_stiffness_data.csv'))

    flca = bush.get('FLCA FR bush', {})
    front_config = {
        'hardpoints': hp['front'], 'spring': springs.get('front', {'rate_N_per_mm':28}),
        'damper': dampers.get('front', {}),
        'bushings': {
            'LCA_front': {'k_axial': flca.get('Static_Z dir.', 1400)/5,
                          'k_radial_y': flca.get('Static_X/Y dir.', 17000),
                          'k_radial_z': flca.get('Static_Z dir.', 1400),
                          'hardening_disp_mm':5.0, 'hardening_factor':2.5},
            'LCA_rear':  {'k_axial': flca.get('Static_Z dir.', 1400)/5,
                          'k_radial_y': flca.get('Static_X/Y dir.', 17000),
                          'k_radial_z': flca.get('Static_Z dir.', 1400),
                          'hardening_disp_mm':5.0, 'hardening_factor':2.5},
            'strut_upper': {'k_axial':200, 'k_radial_y':500, 'k_radial_z':500,
                           'hardening_disp_mm':3.0, 'hardening_factor':4.0},
        },
        'arb': arb.get('front', {'rate_N_per_mm':46.08}),
    }
    sl = bush.get('Spring link bush', {})
    cb = bush.get('Camber bush', {})
    tb = bush.get('Tie blade bush', {})
    tr = bush.get('Track rod bush', {})
    rear_config = {
        'hardpoints': hp['rear'], 'spring': springs.get('rear', {'rate_N_per_mm':44}),
        'damper': dampers.get('rear', {}),
        'bushings': {
            'trailing_arm':     {'k_axial':sl.get('Static_Z dir.',480), 'k_radial_y':sl.get('Static_X/Y dir.',15800), 'k_radial_z':sl.get('Static_Z dir.',480), 'hardening_disp_mm':3.0, 'hardening_factor':2.0},
            'upper_arm':        {'k_axial':cb.get('Static_Z dir.',530), 'k_radial_y':cb.get('Static_X/Y dir.',24500), 'k_radial_z':cb.get('Static_Z dir.',530), 'hardening_disp_mm':3.0, 'hardening_factor':2.5},
            'lower_front_arm':  {'k_axial':tb.get('Static_Z dir.',90), 'k_radial_y':tb.get('Static_Y dir.', tb.get('Static_X/Y dir.',600)), 'k_radial_z':tb.get('Static_Z dir.',90), 'hardening_disp_mm':5.0, 'hardening_factor':3.0},
            'lower_rear_arm':   {'k_axial':tr.get('Static_Z dir.',500), 'k_radial_y':tr.get('Static_X/Y dir.',19000), 'k_radial_z':tr.get('Static_Z dir.',500), 'hardening_disp_mm':3.0, 'hardening_factor':2.5},
        },
        'arb': arb.get('rear', {'rate_N_per_mm':34.5}),
    }
    vehicle_config = {
        'vehicle': {**veh, 'front_unsprung_mass_kg': 22.5, 'rear_unsprung_mass_kg': 17.6},
        'simulation': {'dt_s':0.001, 'duration_s':10.0, 'velocity_kmh':80.0, 'road_class':'B'},
        'bush_measured': bush,
        'damper_fv_curves': {'front': dampers['front'], 'rear': dampers['rear']},
    }
    return front_config, rear_config, vehicle_config
