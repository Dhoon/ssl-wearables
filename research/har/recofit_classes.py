"""RecoFit label -> research class mapping (v1).

Scope: repetitive exercises + Rest. Static and cardio exercises are excluded in this first experiment.

Rules (evidence in docs/RECOFIT_CLASSES.md and data/recofit/processed/prep_report.json):
 R1 Protocol renaming: merge when the names denote the same movement and the two names never
    appear in the same visit (legacy vs new protocol).
    e.g. Pushups -> Pushup, Sit-ups -> Sit-up, Bicep Curl -> Biceps Curl (dumbbell),
         Squat / Squat (arms in front) / Squat (hands behind head) -> Squat (bodyweight)
 R2 Side variants: "(right arm)" and "(label spans both arms)" are merged into the base exercise.
    "(left arm)"-only variants are excluded (Opposite-hand group: the sensor is on the right arm).
 R3 Variants that differ in equipment/load, or that are performed in the same visit, stay separate
    (e.g. Squat (kettlebell / goblet) and Squat (hands behind head) appear together in 25 visits).
 R4 Rest = Non-Exercise + Rest. "Device on Table" is excluded (sensor not worn).
 R5 Classes with fewer than MIN_SUBJECTS subjects after merging are excluded.
 Excluded groups: Static exercise, Walk and run, Machines, Ambiguous exercise, Junk.
"""

REST = "Rest"
MIN_SUBJECTS = 10

INCLUDED_GROUPS = {"Repetitive exercise", "Repetitive non-arm exercise"}

# explicit merges (R1, R2). Names not listed map to themselves if their group is included.
MERGE = {
    # R1 protocol renaming
    "Pushups": "Pushup",
    "Pushup (knee or foot variation)": "Pushup",
    "Sit-ups": "Sit-up",
    "Sit-up (hands positioned behind head)": "Sit-up",
    "Bicep Curl": "Biceps Curl (dumbbell)",
    "Two-arm Dumbbell Curl (both arms, not alternating)": "Biceps Curl (dumbbell)",
    "Squat": "Squat (bodyweight)",
    "Squat (arms in front of body, parallel to ground)": "Squat (bodyweight)",
    "Squat (hands behind head)": "Squat (bodyweight)",
    # R2 side variants
    "Dumbbell Row (knee on bench) (right arm)": "Dumbbell Row (knee on bench)",
    "Dumbbell Row (knee on bench) (label spans both arms)": "Dumbbell Row (knee on bench)",
    "Triceps Kickback (knee on bench) (right arm)": "Triceps Kickback (knee on bench)",
    "Triceps Kickback (knee on bench) (label spans both arms)": "Triceps Kickback (knee on bench)",
    "Lawnmower (right arm)": "Lawnmower",
    "Lawnmower (label spans both arms)": "Lawnmower",
    "Triceps extension (lying down) (right arm)": "Triceps extension (lying down)",
    "Overhead Triceps Extension (label spans both arms)": "Overhead Triceps Extension",
    # R4 rest
    "Non-Exercise": REST,
    "Rest": REST,
}

EXCLUDE = {  # explicit exclusions with reasons (checked before group rules)
    "Device on Table": "R4 sensor not worn",
    "Dumbbell Row (knee on bench) (left arm)": "R2 left-arm only",
    "Triceps Kickback (knee on bench) (left arm)": "R2 left-arm only",
    "Lawnmower (left arm)": "R2 left-arm only",
    "Triceps extension (lying down) (left arm)": "R2 left-arm only",
}


def build_map(activities, groupings):
    """Return {activityName: (className or None, reason)} for every activity name.

    groupings: dict groupName -> list of activity names (exerciseConstants.usefulActivityGroupings)
    """
    group_of = {}
    for g, members in groupings.items():
        for a in members:
            group_of.setdefault(a, set()).add(g)
    out = {}
    for a in activities:
        gs = group_of.get(a, set())
        if a in EXCLUDE:
            out[a] = (None, EXCLUDE[a])
        elif a in MERGE:
            out[a] = (MERGE[a], "merged" if MERGE[a] != a else "kept")
        elif gs & INCLUDED_GROUPS:
            out[a] = (a, "kept")
        else:
            out[a] = (None, "excluded group: " + ("|".join(sorted(gs)) or "none"))
    return out
