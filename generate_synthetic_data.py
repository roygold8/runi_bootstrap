"""
Synthetic Phone Sensor Data Generator
=====================================

Generate synthetic phone sensor data for multiple students over multiple days.
Used to train ML models for detecting problematic internet usage patterns.

Output:
  - sensor_data.csv: Raw sensor readings with PERSON_ID, DAY, timestamps, features
  - labels.csv: Person-level labels (PERSON_ID, PERSONA, LABEL)

Author: Generated for research purposes
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

# ============================================================================
# CONFIGURATION
# ============================================================================
# Main settings - adjust these to control generation
N_PEOPLE = 10                                           # Number of students to generate
N_DAYS = 7                                              # Days per student
INPUT_PATH = "/Users/roygoldfarb/Downloads/train.csv"   # Source sensor data
OUTPUT_SENSOR_PATH = "sensor_data.parquet"              # Output: raw sensor data
OUTPUT_LABELS_PATH = "labels.parquet"                   # Output: person labels

# Timing parameters
WINDOW_SECONDS = 2.56                                   # Sensor reading interval (seconds)
N_ROWS_PER_DAY = int((24 * 60 * 60) / WINDOW_SECONDS)   # ~33,750 rows per day

# Noise injection (adds realism to sampled data)
NOISE_FACTOR = 0.01                                     # 1% of feature std deviation

# Segment lengths for contiguous activity blocks
SEGMENT_MIN_SEC = 120                                   # Minimum segment: 2 minutes
SEGMENT_MAX_SEC = 900                                   # Maximum segment: 15 minutes

# ============================================================================
# PERSONAS
# ============================================================================
# Each persona defines a student archetype with:
#   - label_prob: Probability of being labeled as "problematic" (1)
#   - day_probs: Distribution of day types across the week
#
# | Persona       | Label=1 Prob | Active | Study | Bed  | Computer |
# |---------------|--------------|--------|-------|------|----------|
# | highly_active | 10%          | 45%    | 40%   | 5%   | 10%      |
# | balanced      | 30%          | 15%    | 55%   | 10%  | 20%      |
# | gamer         | 60%          | 5%     | 50%   | 10%  | 35%      |
# | depressed     | 80%          | 5%     | 30%   | 35%  | 30%      |
# ============================================================================
PERSONAS = {
    "highly_active": {
        "label_prob": 0.10,
        "day_probs": {
            "active": 0.45,
            "study": 0.40,
            "bed": 0.05,
            "computer": 0.10
        }
    },
    "balanced": {
        "label_prob": 0.30,
        "day_probs": {
            "active": 0.15,
            "study": 0.55,
            "bed": 0.10,
            "computer": 0.20
        }
    },
    "gamer": {
        "label_prob": 0.60,
        "day_probs": {
            "active": 0.05,
            "study": 0.50,
            "bed": 0.10,
            "computer": 0.35
        }
    },
    "depressed": {
        "label_prob": 0.80,
        "day_probs": {
            "active": 0.05,
            "study": 0.30,
            "bed": 0.35,
            "computer": 0.30
        }
    }
}

# ============================================================================
# DAY TYPES - TIME BLOCK SCHEDULES
# ============================================================================
# Each day type has different activity distributions across time blocks.
# Format: (start_hour, start_min), (end_hour, end_min), {activity: probability}
#
# Activities must match labels in train.csv:
#   LAYING, SITTING, STANDING, WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS
# ============================================================================

# ----------------------------------------------------------------------------
# ACTIVE DAY
# ----------------------------------------------------------------------------
# Characterized by: lots of movement, exercise, regular sleep
# Best for: highly_active persona
#
# | Time Block          | LAYING | SITTING | STANDING | WALKING | UP   | DOWN |
# |---------------------|--------|---------|----------|---------|------|------|
# | 00:00-06:30 Sleep   | 95%    | 3%      | 2%       | 0%      | 0%   | 0%   |
# | 06:30-07:30 Morning | 5%     | 20%     | 35%      | 30%     | 5%   | 5%   |
# | 07:30-08:30 Commute | 0%     | 10%     | 20%      | 50%     | 10%  | 10%  |
# | 08:30-12:30 Active  | 5%     | 30%     | 30%      | 25%     | 5%   | 5%   |
# | 12:30-13:30 Lunch   | 0%     | 40%     | 30%      | 20%     | 5%   | 5%   |
# | 13:30-17:30 Active  | 5%     | 25%     | 30%      | 30%     | 5%   | 5%   |
# | 17:30-19:00 Exercise| 0%     | 10%     | 20%      | 50%     | 10%  | 10%  |
# | 19:00-22:30 Evening | 20%    | 40%     | 25%      | 10%     | 2.5% | 2.5% |
# | 22:30-24:00 Pre-slp | 85%    | 10%     | 5%       | 0%      | 0%   | 0%   |
# ----------------------------------------------------------------------------
ACTIVE_DAY_BLOCKS = [
    ((0, 0),   (6, 30),  {"LAYING": 0.95, "SITTING": 0.03, "STANDING": 0.02}),
    ((6, 30),  (7, 30),  {"LAYING": 0.05, "SITTING": 0.20, "STANDING": 0.35, 
                          "WALKING": 0.30, "WALKING_UPSTAIRS": 0.05, "WALKING_DOWNSTAIRS": 0.05}),
    ((7, 30),  (8, 30),  {"SITTING": 0.10, "STANDING": 0.20, "WALKING": 0.50,
                          "WALKING_UPSTAIRS": 0.10, "WALKING_DOWNSTAIRS": 0.10}),
    ((8, 30),  (12, 30), {"LAYING": 0.05, "SITTING": 0.30, "STANDING": 0.30,
                          "WALKING": 0.25, "WALKING_UPSTAIRS": 0.05, "WALKING_DOWNSTAIRS": 0.05}),
    ((12, 30), (13, 30), {"SITTING": 0.40, "STANDING": 0.30, "WALKING": 0.20,
                          "WALKING_UPSTAIRS": 0.05, "WALKING_DOWNSTAIRS": 0.05}),
    ((13, 30), (17, 30), {"LAYING": 0.05, "SITTING": 0.25, "STANDING": 0.30,
                          "WALKING": 0.30, "WALKING_UPSTAIRS": 0.05, "WALKING_DOWNSTAIRS": 0.05}),
    ((17, 30), (19, 0),  {"SITTING": 0.10, "STANDING": 0.20, "WALKING": 0.50,
                          "WALKING_UPSTAIRS": 0.10, "WALKING_DOWNSTAIRS": 0.10}),
    ((19, 0),  (22, 30), {"LAYING": 0.20, "SITTING": 0.40, "STANDING": 0.25,
                          "WALKING": 0.10, "WALKING_UPSTAIRS": 0.025, "WALKING_DOWNSTAIRS": 0.025}),
    ((22, 30), (24, 0),  {"LAYING": 0.85, "SITTING": 0.10, "STANDING": 0.05}),
]

# ----------------------------------------------------------------------------
# STUDY DAY
# ----------------------------------------------------------------------------
# Characterized by: long sitting periods, library sessions, structured schedule
# Best for: balanced persona
#
# | Time Block          | LAYING | SITTING | STANDING | WALKING | UP   | DOWN |
# |---------------------|--------|---------|----------|---------|------|------|
# | 00:00-07:00 Sleep   | 97%    | 2%      | 1%       | 0%      | 0%   | 0%   |
# | 07:00-08:00 Morning | 5%     | 40%     | 35%      | 15%     | 2.5% | 2.5% |
# | 08:00-09:00 Commute | 0%     | 20%     | 25%      | 40%     | 7.5% | 7.5% |
# | 09:00-12:30 Study 1 | 0%     | 80%     | 12%      | 5%      | 1.5% | 1.5% |
# | 12:30-13:30 Lunch   | 0%     | 50%     | 25%      | 20%     | 2.5% | 2.5% |
# | 13:30-18:00 Study 2 | 0%     | 80%     | 12%      | 5%      | 1.5% | 1.5% |
# | 18:00-19:00 Break   | 0%     | 30%     | 30%      | 30%     | 5%   | 5%   |
# | 19:00-22:30 Evening | 25%    | 50%     | 15%      | 7%      | 1.5% | 1.5% |
# | 22:30-24:00 Pre-slp | 90%    | 7%      | 3%       | 0%      | 0%   | 0%   |
# ----------------------------------------------------------------------------
STUDY_DAY_BLOCKS = [
    ((0, 0),   (7, 0),   {"LAYING": 0.97, "SITTING": 0.02, "STANDING": 0.01}),
    ((7, 0),   (8, 0),   {"LAYING": 0.05, "SITTING": 0.40, "STANDING": 0.35,
                          "WALKING": 0.15, "WALKING_UPSTAIRS": 0.025, "WALKING_DOWNSTAIRS": 0.025}),
    ((8, 0),   (9, 0),   {"SITTING": 0.20, "STANDING": 0.25, "WALKING": 0.40,
                          "WALKING_UPSTAIRS": 0.075, "WALKING_DOWNSTAIRS": 0.075}),
    ((9, 0),   (12, 30), {"SITTING": 0.80, "STANDING": 0.12, "WALKING": 0.05,
                          "WALKING_UPSTAIRS": 0.015, "WALKING_DOWNSTAIRS": 0.015}),
    ((12, 30), (13, 30), {"SITTING": 0.50, "STANDING": 0.25, "WALKING": 0.20,
                          "WALKING_UPSTAIRS": 0.025, "WALKING_DOWNSTAIRS": 0.025}),
    ((13, 30), (18, 0),  {"SITTING": 0.80, "STANDING": 0.12, "WALKING": 0.05,
                          "WALKING_UPSTAIRS": 0.015, "WALKING_DOWNSTAIRS": 0.015}),
    ((18, 0),  (19, 0),  {"SITTING": 0.30, "STANDING": 0.30, "WALKING": 0.30,
                          "WALKING_UPSTAIRS": 0.05, "WALKING_DOWNSTAIRS": 0.05}),
    ((19, 0),  (22, 30), {"LAYING": 0.25, "SITTING": 0.50, "STANDING": 0.15,
                          "WALKING": 0.07, "WALKING_UPSTAIRS": 0.015, "WALKING_DOWNSTAIRS": 0.015}),
    ((22, 30), (24, 0),  {"LAYING": 0.90, "SITTING": 0.07, "STANDING": 0.03}),
]

# ----------------------------------------------------------------------------
# STAY-IN-BED DAY
# ----------------------------------------------------------------------------
# Characterized by: extended sleep, late wake, minimal activity
# Best for: depressed persona
#
# | Time Block          | LAYING | SITTING | STANDING | WALKING | UP   | DOWN |
# |---------------------|--------|---------|----------|---------|------|------|
# | 00:00-10:00 Sleep   | 95%    | 3%      | 2%       | 0%      | 0%   | 0%   |
# | 10:00-12:00 Late AM | 60%    | 30%     | 7%       | 3%      | 0%   | 0%   |
# | 12:00-13:00 Lunch   | 30%    | 50%     | 15%      | 5%      | 0%   | 0%   |
# | 13:00-18:00 Afternoon| 55%   | 35%     | 7%       | 3%      | 0%   | 0%   |
# | 18:00-19:00 Dinner  | 20%    | 60%     | 15%      | 5%      | 0%   | 0%   |
# | 19:00-23:00 Evening | 65%    | 28%     | 5%       | 2%      | 0%   | 0%   |
# | 23:00-24:00 Pre-slp | 90%    | 8%      | 2%       | 0%      | 0%   | 0%   |
# ----------------------------------------------------------------------------
BED_DAY_BLOCKS = [
    ((0, 0),   (10, 0),  {"LAYING": 0.95, "SITTING": 0.03, "STANDING": 0.02}),
    ((10, 0),  (12, 0),  {"LAYING": 0.60, "SITTING": 0.30, "STANDING": 0.07, "WALKING": 0.03}),
    ((12, 0),  (13, 0),  {"LAYING": 0.30, "SITTING": 0.50, "STANDING": 0.15, "WALKING": 0.05}),
    ((13, 0),  (18, 0),  {"LAYING": 0.55, "SITTING": 0.35, "STANDING": 0.07, "WALKING": 0.03}),
    ((18, 0),  (19, 0),  {"LAYING": 0.20, "SITTING": 0.60, "STANDING": 0.15, "WALKING": 0.05}),
    ((19, 0),  (23, 0),  {"LAYING": 0.65, "SITTING": 0.28, "STANDING": 0.05, "WALKING": 0.02}),
    ((23, 0),  (24, 0),  {"LAYING": 0.90, "SITTING": 0.08, "STANDING": 0.02}),
]

# ----------------------------------------------------------------------------
# MOSTLY-COMPUTER DAY
# ----------------------------------------------------------------------------
# Characterized by: extended sitting, late sleep, screen time
# Best for: gamer persona
#
# | Time Block          | LAYING | SITTING | STANDING | WALKING | UP   | DOWN |
# |---------------------|--------|---------|----------|---------|------|------|
# | 00:00-01:30 Late Scrn| 10%   | 85%     | 5%       | 0%      | 0%   | 0%   |
# | 01:30-09:00 Sleep   | 95%    | 3%      | 2%       | 0%      | 0%   | 0%   |
# | 09:00-10:00 Late AM | 30%    | 50%     | 15%      | 5%      | 0%   | 0%   |
# | 10:00-12:30 Comp 1  | 5%     | 85%     | 7%       | 3%      | 0%   | 0%   |
# | 12:30-13:00 QuikLnch| 5%     | 75%     | 15%      | 5%      | 0%   | 0%   |
# | 13:00-18:00 Comp 2  | 5%     | 85%     | 7%       | 3%      | 0%   | 0%   |
# | 18:00-19:00 Dinner  | 10%    | 70%     | 15%      | 5%      | 0%   | 0%   |
# | 19:00-24:00 Eve Scrn| 15%    | 75%     | 7%       | 3%      | 0%   | 0%   |
# ----------------------------------------------------------------------------
COMPUTER_DAY_BLOCKS = [
    ((0, 0),   (1, 30),  {"LAYING": 0.10, "SITTING": 0.85, "STANDING": 0.05}),
    ((1, 30),  (9, 0),   {"LAYING": 0.95, "SITTING": 0.03, "STANDING": 0.02}),
    ((9, 0),   (10, 0),  {"LAYING": 0.30, "SITTING": 0.50, "STANDING": 0.15, "WALKING": 0.05}),
    ((10, 0),  (12, 30), {"LAYING": 0.05, "SITTING": 0.85, "STANDING": 0.07, "WALKING": 0.03}),
    ((12, 30), (13, 0),  {"LAYING": 0.05, "SITTING": 0.75, "STANDING": 0.15, "WALKING": 0.05}),
    ((13, 0),  (18, 0),  {"LAYING": 0.05, "SITTING": 0.85, "STANDING": 0.07, "WALKING": 0.03}),
    ((18, 0),  (19, 0),  {"LAYING": 0.10, "SITTING": 0.70, "STANDING": 0.15, "WALKING": 0.05}),
    ((19, 0),  (24, 0),  {"LAYING": 0.15, "SITTING": 0.75, "STANDING": 0.07, "WALKING": 0.03}),
]

# Map day type names to their block definitions
DAY_TYPE_BLOCKS = {
    "active": ACTIVE_DAY_BLOCKS,
    "study": STUDY_DAY_BLOCKS,
    "bed": BED_DAY_BLOCKS,
    "computer": COMPUTER_DAY_BLOCKS,
}

# ============================================================================
# LOAD SOURCE DATA
# ============================================================================
print("Loading source data...")
df = pd.read_csv(INPUT_PATH)
label_col = df.columns[-1]

# Identify numeric columns for noise injection
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if "subject" in numeric_cols:
    numeric_cols.remove("subject")
stds = df[numeric_cols].std()

# Build label-to-indices mapping for fast sampling
labels_in_data = sorted(df[label_col].unique().tolist())
label_to_idx = {lab: df.index[df[label_col] == lab].to_numpy() for lab in labels_in_data}

print(f"  Loaded {len(df)} rows with {len(labels_in_data)} activity types")
print(f"  Activities: {labels_in_data}")

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def dt_at(day_start, h, m):
    """Convert hour/minute to datetime, allowing 24:00 for end of day."""
    if h == 24 and m == 0:
        return day_start + timedelta(days=1)
    return day_start.replace(hour=h, minute=m, second=0, microsecond=0)


def choose_activity(dist):
    """Randomly choose an activity based on probability distribution."""
    acts = list(dist.keys())
    probs = np.array(list(dist.values()), dtype=float)
    probs = probs / probs.sum()  # Normalize
    return np.random.choice(acts, p=probs)


def assign_persona():
    """Randomly assign a persona with weighted probability."""
    personas = ["balanced", "gamer", "highly_active", "depressed"]
    weights = [0.60, 0.15, 0.15, 0.10]
    return np.random.choice(personas, p=weights)


def assign_label(persona):
    """Generate 0/1 label based on persona's problematic probability."""
    return 1 if np.random.random() < PERSONAS[persona]["label_prob"] else 0


def select_day_type(persona):
    """Select a day type based on persona's day probabilities."""
    day_probs = PERSONAS[persona]["day_probs"]
    day_types = list(day_probs.keys())
    probs = list(day_probs.values())
    return np.random.choice(day_types, p=probs)


def generate_day_labels(day_start, blocks):
    """
    Generate activity labels for one full day using time blocks.
    Returns array of activity labels (one per WINDOW_SECONDS interval).
    """
    labels = np.empty(N_ROWS_PER_DAY, dtype=object)
    time_seconds = np.array([i * WINDOW_SECONDS for i in range(N_ROWS_PER_DAY)])
    
    for (sh, sm), (eh, em), dist in blocks:
        start_dt = dt_at(day_start, sh, sm)
        end_dt = dt_at(day_start, eh, em)
        start_sec = (start_dt - day_start).total_seconds()
        end_sec = (end_dt - day_start).total_seconds()
        
        idx = np.where((time_seconds >= start_sec) & (time_seconds < end_sec))[0]
        if len(idx) == 0:
            continue
        
        # Generate contiguous segments within this block
        i = 0
        while i < len(idx):
            seg_len_sec = np.random.randint(SEGMENT_MIN_SEC, SEGMENT_MAX_SEC + 1)
            seg_len_rows = max(int(seg_len_sec / WINDOW_SECONDS), 1)
            
            act = choose_activity(dist)
            j = min(i + seg_len_rows, len(idx))
            labels[idx[i:j]] = act
            i = j
    
    return labels


def generate_day_data(person_id, day_num, day_type, day_start):
    """
    Generate one full day of sensor data for a person.
    Returns DataFrame with all columns.
    """
    blocks = DAY_TYPE_BLOCKS[day_type]
    
    # Generate timestamps
    timestamps = [day_start + timedelta(seconds=i * WINDOW_SECONDS) 
                  for i in range(N_ROWS_PER_DAY)]
    time_of_day = [ts.time().strftime("%H:%M:%S") for ts in timestamps]
    
    # Generate activity labels
    activity_labels = generate_day_labels(day_start, blocks)
    
    # Check for unassigned labels
    if np.any(pd.isna(activity_labels)):
        raise RuntimeError(f"Some labels unassigned for person {person_id}, day {day_num}")
    
    # Sample source data rows based on activity labels
    source_indices = np.empty(N_ROWS_PER_DAY, dtype=int)
    for lab in labels_in_data:
        mask = (activity_labels == lab)
        count = int(mask.sum())
        if count > 0:
            source_indices[mask] = np.random.choice(label_to_idx[lab], size=count, replace=True)
    
    # Build output DataFrame
    base = df.loc[source_indices].copy()
    base[label_col] = activity_labels
    
    # Add noise to numeric columns
    if NOISE_FACTOR and NOISE_FACTOR > 0:
        for col in numeric_cols:
            sigma = float(stds[col]) if pd.notna(stds[col]) else 0.0
            if sigma > 0:
                base[col] = base[col] + np.random.normal(0, NOISE_FACTOR * sigma, size=N_ROWS_PER_DAY)
    
    # Combine with metadata
    out = pd.concat([
        pd.DataFrame({
            "PERSON_ID": person_id,
            "DAY": day_num,
            "TIMESTAMP": timestamps,
            "TIME_OF_DAY": time_of_day
        }),
        base.reset_index(drop=True)
    ], axis=1)
    
    # Remove subject column if present
    if "subject" in out.columns:
        out = out.drop(columns=["subject"])
    
    return out


# ============================================================================
# MAIN GENERATION LOOP
# ============================================================================
print(f"\nGenerating data for {N_PEOPLE} people over {N_DAYS} days each...")
print("="*60)

all_sensor_data = []
labels_data = []
generation_metadata = []  # Track day types for statistics

for person_id in range(1, N_PEOPLE + 1):
    # Assign persona and label
    persona = assign_persona()
    label = assign_label(persona)
    labels_data.append({
        "PERSON_ID": person_id,
        "PERSONA": persona,
        "LABEL": label
    })
    
    person_day_types = []
    
    # Generate each day
    for day_num in range(1, N_DAYS + 1):
        day_type = select_day_type(persona)
        person_day_types.append(day_type)
        
        # Calculate day start (day 1 = Jan 1, 2025, etc.)
        day_start = datetime(2025, 1, day_num, 0, 0, 0)
        
        # Generate sensor data
        day_data = generate_day_data(person_id, day_num, day_type, day_start)
        all_sensor_data.append(day_data)
    
    generation_metadata.append({
        "PERSON_ID": person_id,
        "PERSONA": persona,
        "LABEL": label,
        "DAY_TYPES": person_day_types
    })
    
    print(f"  Person {person_id:2d}: {persona:15s} | Label: {label} | Days: {person_day_types}")

# ============================================================================
# SAVE OUTPUT FILES
# ============================================================================
print("\n" + "="*60)
print("Saving output files...")

# Combine all sensor data
print("  [1/3] Concatenating dataframes...")
sensor_df = pd.concat(all_sensor_data, ignore_index=True)
print(f"        Done. Total rows: {len(sensor_df):,}")

print(f"  [2/3] Writing {OUTPUT_SENSOR_PATH}... (this may take a minute)")
sensor_df.to_parquet(OUTPUT_SENSOR_PATH, index=False)
print(f"        ✓ Saved: {OUTPUT_SENSOR_PATH}")

# Save labels
print(f"  [3/3] Writing {OUTPUT_LABELS_PATH}...")
labels_df = pd.DataFrame(labels_data)
labels_df.to_parquet(OUTPUT_LABELS_PATH, index=False)
print(f"        ✓ Saved: {OUTPUT_LABELS_PATH} ({len(labels_df)} rows)")

# ============================================================================
# VISUALIZATION / SUMMARY STATISTICS
# ============================================================================
print("\n" + "="*60)
print("GENERATION SUMMARY")
print("="*60)

# 1. Label distribution by persona
print("\n1. LABEL DISTRIBUTION BY PERSONA:")
print("-"*40)
label_stats = labels_df.groupby("PERSONA")["LABEL"].agg(["count", "sum", "mean"])
label_stats.columns = ["Total", "Problematic (1)", "Probability"]
label_stats["Probability"] = label_stats["Probability"].round(2)
print(label_stats.to_string())

# 2. Day type distribution per persona
print("\n2. DAY TYPE DISTRIBUTION PER PERSONA:")
print("-"*40)
meta_df = pd.DataFrame(generation_metadata)
for persona in PERSONAS.keys():
    persona_data = meta_df[meta_df["PERSONA"] == persona]
    if len(persona_data) == 0:
        continue
    all_days = [d for days in persona_data["DAY_TYPES"] for d in days]
    day_counts = pd.Series(all_days).value_counts(normalize=True).round(2)
    expected = PERSONAS[persona]["day_probs"]
    print(f"\n  {persona.upper()}:")
    print(f"    Expected: {expected}")
    print(f"    Actual:   {day_counts.to_dict()}")


# 4. Per-persona activity breakdown
print("\n4. ACTIVITY DISTRIBUTION PER PERSONA:")
print("-"*40)
for persona in PERSONAS.keys():
    persona_ids = labels_df[labels_df["PERSONA"] == persona]["PERSON_ID"].tolist()
    if len(persona_ids) == 0:
        continue
    persona_data = sensor_df[sensor_df["PERSON_ID"].isin(persona_ids)]
    activity_dist = persona_data[activity_col].value_counts(normalize=True).round(3)
    print(f"\n  {persona.upper()}:")
    for act, pct in activity_dist.items():
        print(f"    {act:20s}: {pct:.1%}")

print("\n" + "="*60)
print("Generation complete!")
print("="*60)

# ============================================================================
# PER-PERSON VISUALIZATION
# ============================================================================
print("\n" + "="*60)
print("GENERATING PER-PERSON VISUALIZATIONS")
print("="*60)

# Create output directory for graphs
GRAPHS_DIR = "person_graphs"
os.makedirs(GRAPHS_DIR, exist_ok=True)

# Color mapping for activities
ACTIVITY_COLORS = {
    "LAYING": "#2c3e50",           # Dark blue-gray (sleep/rest)
    "SITTING": "#e74c3c",          # Red (sedentary - potentially problematic)
    "STANDING": "#f39c12",         # Orange (light activity)
    "WALKING": "#27ae60",          # Green (active)
    "WALKING_UPSTAIRS": "#3498db", # Blue (very active)
    "WALKING_DOWNSTAIRS": "#9b59b6" # Purple (very active)
}

def generate_person_heatmap(person_id, person_df, persona, label, day_types):
    """
    Generate a 24-hour activity timeline heatmap for one person.
    Shows all days stacked vertically with hours on x-axis.
    """
    fig, ax = plt.subplots(figsize=(16, 8))
    
    # Get unique days
    days = sorted(person_df["DAY"].unique())
    n_days = len(days)
    
    # Create heatmap data (one row per day, one column per 15-min block for visibility)
    # Aggregate to 15-minute blocks (instead of 2.56 seconds) for clearer visualization
    block_minutes = 15
    blocks_per_day = int(24 * 60 / block_minutes)
    
    for day_idx, day in enumerate(days):
        day_data = person_df[person_df["DAY"] == day].copy()
        day_data["HOUR"] = pd.to_datetime(day_data["TIMESTAMP"]).dt.hour
        day_data["MINUTE"] = pd.to_datetime(day_data["TIMESTAMP"]).dt.minute
        day_data["BLOCK"] = (day_data["HOUR"] * 60 + day_data["MINUTE"]) // block_minutes
        
        # For each block, get the most common activity
        for block in range(blocks_per_day):
            block_data = day_data[day_data["BLOCK"] == block]
            if len(block_data) == 0:
                continue
            
            # Get most common activity in this block
            most_common = block_data[activity_col].mode()
            if len(most_common) == 0:
                continue
            activity = most_common.iloc[0]
            
            # Draw rectangle
            color = ACTIVITY_COLORS.get(activity, "#95a5a6")
            rect = plt.Rectangle(
                (block * block_minutes / 60, n_days - day_idx - 1),  # x, y
                block_minutes / 60,  # width (in hours)
                0.9,  # height
                facecolor=color,
                edgecolor='white',
                linewidth=0.1
            )
            ax.add_patch(rect)
    
    # Formatting
    ax.set_xlim(0, 24)
    ax.set_ylim(0, n_days)
    ax.set_xlabel("Hour of Day", fontsize=12)
    ax.set_ylabel("Day", fontsize=12)
    
    # X-axis: hours
    ax.set_xticks(range(0, 25, 2))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 2)])
    
    # Y-axis: day labels with day types
    y_labels = [f"Day {d} ({day_types[d-1]})" for d in days]
    ax.set_yticks([n_days - i - 0.5 for i in range(n_days)])
    ax.set_yticklabels(y_labels)
    
    # Title
    label_text = "PROBLEMATIC" if label == 1 else "NORMAL"
    label_color = "#e74c3c" if label == 1 else "#27ae60"
    title = f"Person {person_id} - {persona.upper()} - "
    ax.set_title(title, fontsize=14, fontweight='bold', loc='left')
    ax.text(0.5, 1.02, label_text, transform=ax.transAxes, fontsize=14, 
            fontweight='bold', color=label_color, ha='center', va='bottom')
    
    # Legend
    legend_patches = [mpatches.Patch(color=color, label=act) 
                      for act, color in ACTIVITY_COLORS.items()]
    ax.legend(handles=legend_patches, loc='upper right', ncol=2, 
              fontsize=9, framealpha=0.9)
    
    # Grid for hour markers
    for h in range(0, 25, 6):
        ax.axvline(x=h, color='gray', linewidth=0.5, alpha=0.5)
    
    plt.tight_layout()
    
    # Save
    output_path = os.path.join(GRAPHS_DIR, f"person_{person_id:02d}_{persona}.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    return output_path

# Generate graphs for each person
total_people = len(generation_metadata)
print(f"\nSaving graphs to '{GRAPHS_DIR}/'...")
for i, meta in enumerate(generation_metadata, 1):
    person_id = meta["PERSON_ID"]
    persona = meta["PERSONA"]
    label = meta["LABEL"]
    day_types = meta["DAY_TYPES"]
    
    print(f"  [{i}/{total_people}] Generating graph for person {person_id} ({persona})...", end=" ", flush=True)
    
    # Get this person's data
    person_df = sensor_df[sensor_df["PERSON_ID"] == person_id]
    
    # Generate and save heatmap
    output_path = generate_person_heatmap(person_id, person_df, persona, label, day_types)
    print("✓")

print(f"\n✅ Generated {len(generation_metadata)} person graphs in '{GRAPHS_DIR}/'")
print("="*60)

