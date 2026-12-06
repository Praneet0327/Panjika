import os
import json
import random
import numpy as np
import pandas as pd
from collections import defaultdict

def generate_xfactor_splits():
    base = r'C:\Users\prane\Desktop\Selenographia\X-Factor\X-factor Curated Lunar Pairs'
    csv_path = os.path.join(base, 'mapping.csv')
    df_map = pd.read_csv(csv_path)

    dirs = sorted([d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))])
    print(f"[Panjika] Scanning X-Factor curated pairs: {len(dirs)} directories on disk.")

    records = []
    for d in dirs:
        p = os.path.join(base, d)
        files = set(os.listdir(p))
        
        meta_path = os.path.join(p, 'metadata.json')
        meta = {}
        if os.path.exists(meta_path):
            try:
                with open(meta_path, 'r') as f:
                    meta = json.load(f)
            except Exception:
                pass
                
        m_row = df_map[df_map['new_pair'] == d]
        orig_pair = m_row.iloc[0]['original_pair'] if len(m_row) > 0 else d
        scale = m_row.iloc[0]['scale'] if len(m_row) > 0 else 'unknown'
        
        # Check image files
        has_source = any(f in files for f in ['source.npy', 'source_ls.npy', 'source.png', 'source_ls.png'])
        has_ref = any(f in files for f in ['reference.npy', 'reference_ls.npy', 'reference.png', 'reference_ls.png'])
        is_usable = has_source and has_ref
        
        records.append({
            'pair_dir': d,
            'has_meta': bool(meta),
            'orig_pair': orig_pair,
            'scale': scale,
            'product_source': meta.get('product_source'),
            'product_reference': meta.get('product_reference'),
            'sensor_source': meta.get('sensor_source'),
            'sensor_reference': meta.get('sensor_reference'),
            'center_lat': meta.get('center_lat'),
            'center_lon': meta.get('center_lon'),
            'source_res_m': meta.get('source_resolution_m'),
            'ref_res_m': meta.get('reference_resolution_m'),
            'sun_azimuth_source': meta.get('source_solar_angles', {}).get('sun_azimuth_deg'),
            'sun_azimuth_ref': meta.get('reference_solar_angles', {}).get('sun_azimuth_deg'),
            'sun_elevation_source': meta.get('source_solar_angles', {}).get('sun_elevation_deg'),
            'sun_elevation_ref': meta.get('reference_solar_angles', {}).get('sun_elevation_deg'),
            'files_count': len(files),
            'has_native_npy': ('source.npy' in files and 'reference.npy' in files),
            'has_ls_npy': ('source_ls.npy' in files and 'reference_ls.npy' in files),
            'has_png': ('source.png' in files and 'reference.png' in files),
            'has_ls_png': ('source_ls.png' in files and 'reference_ls.png' in files),
            'is_usable': is_usable
        })

    df = pd.DataFrame(records)

    # Resolve missing sensor and product info using original_pair where available
    for col in ['sensor_source', 'sensor_reference', 'product_source', 'product_reference', 'center_lat', 'center_lon', 'source_res_m', 'ref_res_m']:
        mapping_dict = df[df[col].notnull()].groupby('orig_pair')[col].first().to_dict()
        df[col] = df[col].fillna(df['orig_pair'].map(mapping_dict))

    df['sensor_pair'] = df['sensor_source'].fillna('Unknown') + ' -> ' + df['sensor_reference'].fillna('Unknown')

    # Deterministic seed for reproducible planetary splits
    SEED = 42
    rng = random.Random(SEED)

    # Stratified grouping by orig_pair to prevent cross-scale / spatial geographic data leakage
    df_usable = df[df['is_usable']].copy()

    sensor_to_groups = defaultdict(list)
    for orig_pair, grp in df_usable.groupby('orig_pair'):
        sp = grp['sensor_pair'].mode()[0]
        sample_count = len(grp)
        sensor_to_groups[sp].append((orig_pair, sample_count))

    train_groups = set()
    val_groups = set()
    test_groups = set()

    for sp, groups in sorted(sensor_to_groups.items()):
        rng.shuffle(groups)
        total_samples = sum(count for _, count in groups)
        
        if len(groups) == 1:
            # 1 group: assign to train (or test if cross-modal)
            if 'LRO' in sp:
                test_groups.add(groups[0][0])
            else:
                train_groups.add(groups[0][0])
        elif len(groups) == 2:
            # 2 groups: 1 in train, 1 in test
            train_groups.add(groups[0][0])
            test_groups.add(groups[1][0])
        elif len(groups) == 3:
            train_groups.add(groups[0][0])
            val_groups.add(groups[1][0])
            test_groups.add(groups[2][0])
        else:
            # Target samples: 70% train, 15% val, 15% test
            target_train = 0.70 * total_samples
            target_val = 0.15 * total_samples
            target_test = 0.15 * total_samples
            
            curr_train = 0
            curr_val = 0
            curr_test = 0
            
            for orig, count in groups:
                if curr_train + count <= target_train or (curr_train < target_train and (target_train - curr_train >= target_val - curr_val)):
                    train_groups.add(orig)
                    curr_train += count
                elif curr_val + count <= target_val or curr_val < target_val:
                    val_groups.add(orig)
                    curr_val += count
                else:
                    test_groups.add(orig)
                    curr_test += count

    # Assign split
    def assign_split(row):
        if not row['is_usable']:
            return 'excluded_unusable'
        orig = row['orig_pair']
        if orig in train_groups:
            return 'train'
        elif orig in val_groups:
            return 'val'
        elif orig in test_groups:
            return 'test'
        return 'train'

    df['split'] = df.apply(assign_split, axis=1)

    # Verification: check that no orig_pair crosses split boundaries
    leakage_detected = False
    for orig, grp in df[df['is_usable']].groupby('orig_pair'):
        unique_splits = grp['split'].unique()
        if len(unique_splits) > 1:
            print(f"[ERROR] Data leakage detected for {orig}: splits={unique_splits}")
            leakage_detected = True
    if not leakage_detected:
        print("[VERIFIED] Zero data leakage: No original_pair spans across Train/Val/Test boundaries.")

    # Generate JSON format
    splits_json = {
        "metadata": {
            "dataset_name": "X-Factor Curated Lunar Pairs",
            "total_directories": len(df),
            "total_usable_pairs": int(df['is_usable'].sum()),
            "excluded_unusable": int((~df['is_usable']).sum()),
            "train_count": int((df['split'] == 'train').sum()),
            "val_count": int((df['split'] == 'val').sum()),
            "test_count": int((df['split'] == 'test').sum()),
            "split_ratio": "70% Train / 15% Val / 15% Test",
            "grouping_strategy": "Group-Stratified by original_pair (Zero geographic/multi-scale leakage)",
            "seed": SEED
        },
        "train": df[df['split'] == 'train']['pair_dir'].tolist(),
        "val": df[df['split'] == 'val']['pair_dir'].tolist(),
        "test": df[df['split'] == 'test']['pair_dir'].tolist(),
        "excluded_unusable": df[df['split'] == 'excluded_unusable']['pair_dir'].tolist()
    }

    # Output paths in X-Factor
    xfactor_dir = r'C:\Users\prane\Desktop\Selenographia\X-Factor'
    json_path = os.path.join(xfactor_dir, 'splits.json')
    master_csv_path = os.path.join(xfactor_dir, 'dataset_splits.csv')
    train_csv_path = os.path.join(xfactor_dir, 'train.csv')
    val_csv_path = os.path.join(xfactor_dir, 'val.csv')
    test_csv_path = os.path.join(xfactor_dir, 'test.csv')

    with open(json_path, 'w') as f:
        json.dump(splits_json, f, indent=2)
    print(f"[SAVED] {json_path}")

    df.to_csv(master_csv_path, index=False)
    print(f"[SAVED] {master_csv_path}")

    df[df['split'] == 'train'].to_csv(train_csv_path, index=False)
    df[df['split'] == 'val'].to_csv(val_csv_path, index=False)
    df[df['split'] == 'test'].to_csv(test_csv_path, index=False)
    print(f"[SAVED] Split CSVs: train.csv ({len(df[df['split']=='train'])}), val.csv ({len(df[df['split']=='val'])}), test.csv ({len(df[df['split']=='test'])})")

    # Also mirror into data/splits
    panjika_splits_dir = r'C:\Users\prane\Desktop\Selenographia\Panjika\data\splits'
    os.makedirs(panjika_splits_dir, exist_ok=True)
    
    with open(os.path.join(panjika_splits_dir, 'splits.json'), 'w') as f:
        json.dump(splits_json, f, indent=2)
    df.to_csv(os.path.join(panjika_splits_dir, 'dataset_splits.csv'), index=False)
    df[df['split'] == 'train'].to_csv(os.path.join(panjika_splits_dir, 'train.csv'), index=False)
    df[df['split'] == 'val'].to_csv(os.path.join(panjika_splits_dir, 'val.csv'), index=False)
    df[df['split'] == 'test'].to_csv(os.path.join(panjika_splits_dir, 'test.csv'), index=False)
    print(f"[MIRRORED] Saved splits directly to Panjika package at: {panjika_splits_dir}")

    # Summary statistics
    print("\n" + "="*70)
    print("X-FACTOR DATASET SPLIT SUMMARY")
    print("="*70)
    print(f"Total Directories:      {len(df):>5}")
    print(f"Usable Pairs:           {len(df_usable):>5} (100.0%)")
    print(f"  |-- Training:         {splits_json['metadata']['train_count']:>5} ({splits_json['metadata']['train_count']/len(df_usable)*100:.1f}%)")
    print(f"  |-- Validation:       {splits_json['metadata']['val_count']:>5} ({splits_json['metadata']['val_count']/len(df_usable)*100:.1f}%)")
    print(f"  +-- Testing:          {splits_json['metadata']['test_count']:>5} ({splits_json['metadata']['test_count']/len(df_usable)*100:.1f}%)")
    print(f"Excluded Incomplete:    {splits_json['metadata']['excluded_unusable']:>5}")
    print("="*70)
    print("\nSensor Distribution:")
    print(pd.crosstab(df['sensor_pair'], df['split']))
    print("\nScale Footprint Distribution:")
    print(pd.crosstab(df['scale'], df['split']))
    print("\nNative Floating-Point (.npy) Available:")
    print(pd.crosstab(df['has_native_npy'], df['split']))

if __name__ == '__main__':
    generate_xfactor_splits()
