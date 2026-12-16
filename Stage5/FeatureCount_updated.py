"""Extract handcrafted features using existing Stage 3 samples and windows."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = PROJECT_ROOT / 'Stage 3' / 'Stage3Data'
WINDOW_DIR = PROJECT_ROOT / 'Stage 3' / 'Windows'
OUTPUT_DIR = PROJECT_ROOT / "Stage5" / "NewStage5Data"
GAZE_OFFSET_SECONDS = 0.0  # Must match YOLOOfline.py
MAX_GAP = 0.1


def prepare_samples(df):
    df = df.sort_values('timestamp').reset_index(drop=True).copy()
    df = df[np.isfinite(df.timestamp)].copy()
    df['time'] = df.timestamp + GAZE_OFFSET_SECONDS
    dt = df.time.diff()
    df['event_id'] = (df.event.ne(df.event.shift()) | (dt > MAX_GAP) | (dt <= 0)).cumsum()
    df['next_time'] = df.time.shift(-1)
    return df


def stats(values, operation):
    values = pd.Series(values, dtype=float).dropna()
    return float(getattr(values, operation)()) if len(values) else np.nan


def extract_features(samples, start, end, window):
    duration = end - start
    w = samples[(samples.time >= start) & (samples.time < end)]
    # Include the preceding sample for intervals crossing the left boundary.
    intervals = samples.copy()
    dt = intervals.next_time - intervals.time
    intervals['seconds'] = (np.minimum(intervals.next_time, end) - np.maximum(intervals.time, start)).clip(lower=0).where((dt > 0) & (dt <= MAX_GAP), 0).fillna(0)
    intervals = intervals[intervals.seconds > 0]
    f = {}
    usable = w[w.gaze_valid & ~w.blink]
    fix = intervals[(intervals.event == 'fixation') & intervals.gaze_valid & ~intervals.blink]
    for aoi in ('Robot', 'TV'):
        prefix = aoi.lower()
        durations = fix[fix.aoi_id == aoi].groupby('event_id').seconds.sum()
        f[prefix+'_fixation_count'] = len(durations)
        f[prefix+'_total_fixation_duration'] = durations.sum()
        f[prefix+'_mean_fixation_duration'] = durations.mean() if len(durations) else np.nan
        raw = window.get(prefix+'_dwell_durations')
        f[prefix+'_visit_count'] = len(json.loads(raw)) if pd.notna(raw) else np.nan
    saccades = usable[usable.event == 'saccade'].groupby('event_id')
    f['saccade_count'] = saccades.ngroups
    f['saccade_rate'] = saccades.ngroups / duration
    f['mean_saccade_velocity'] = stats(saccades.velocity.mean(), 'mean')
    f['max_saccade_velocity'] = stats(usable.loc[usable.event == 'saccade','velocity'], 'max')
    # Amplitude is the observed displacement inside this window; retain native angle units.
    amps = [np.hypot(g.angle_x.iloc[-1]-g.angle_x.iloc[0], g.angle_y.iloc[-1]-g.angle_y.iloc[0]) for _,g in saccades if len(g)>=2]
    f['mean_saccade_amplitude'] = stats(amps,'mean')
    f['max_saccade_amplitude'] = stats(amps,'max')
    dispersion = usable[usable.event == 'fixation'].groupby('event_id')[['angle_x','angle_y']].std()
    disp = np.hypot(dispersion.angle_x, dispersion.angle_y)
    f['mean_fixation_dispersion'] = stats(disp,'mean')
    f['max_fixation_dispersion'] = stats(disp,'max')
    all_fix = fix.groupby('event_id').seconds.sum()
    f['fixation_count'] = len(all_fix)
    f['mean_fixation_duration'] = stats(all_fix,'mean')
    f['total_fixation_duration'] = all_fix.sum()
    f['blink_count'] = w.loc[w.blink,'blink_number'].nunique()
    f['blink_rate'] = f['blink_count']/duration
    pupil = w.loc[~w.blink,'pupil_mean']
    f['pupil_mean'] = stats(pupil,'mean')
    f['pupil_std'] = stats(pupil,'std')
    f['max_pupil_dilation'] = stats(w.loc[~w.blink,'pupil_corrected'],'max')
    p = w[['time','pupil_corrected']].dropna()
    f['pupil_slope'] = float(np.polyfit(p.time-start,p.pupil_corrected,1)[0]) if p.time.nunique()>1 else np.nan
    transitions = []
    previous = None
    previous_time = None
    seen_robot = False
    returns = 0
    for row in w.itertuples():
        aoi = row.aoi_id
        if aoi not in ('Robot','TV','none') or not row.gaze_valid or row.blink:
            previous = previous_time = None
            continue
        if previous_time is None or not 0 < row.time-previous_time <= MAX_GAP:
            previous = None
        if previous is not None and aoi != previous:
            transitions.append((previous,aoi))
            if aoi == 'Robot' and seen_robot:
                returns += 1
        if aoi == 'Robot':
            seen_robot = True
        previous, previous_time = aoi, row.time
    f['aoi_transitions'] = len(transitions)
    probabilities = np.array(list(Counter(transitions).values()),dtype=float)
    if len(probabilities):
        probabilities /= probabilities.sum()
    f['transition_entropy'] = float(-np.sum(probabilities*np.log2(probabilities)))
    f['robot_return_count'] = returns
    f['robot_return_rate'] = returns/duration
    if window.get('dominant_aoi') == 'unknown':
        for key in list(f):
            if key.startswith(('robot_','tv_','aoi_','transition_')):
                f[key] = np.nan
    if usable.empty:
        for key in list(f):
            if not key.startswith(('blink_', 'pupil_', 'max_pupil', 'robot_visit', 'tv_visit')):
                f[key] = np.nan

    # Determine the dominant task within the sliding window
    tasks = w["task"].dropna().value_counts()

    f["task"] = tasks.index[0] if not tasks.empty else "unknown"

    return f


def process_participant(sample_path, window_path, output_path):
    samples = prepare_samples(pd.read_csv(sample_path))
    windows = pd.read_csv(window_path)
    times = samples.time.to_numpy()
    results = []
    for window in windows.to_dict('records'):
        start, end = window['start_time'], window['end_time']
        left, right = np.searchsorted(times,[start,end])
        if right-left != window['total_samples']:
            raise ValueError(f'{sample_path.name}: sample count mismatch in window {window["window_id"]}; check timestamps and offset')
        nearby = samples.iloc[max(0,left-1):min(len(samples),right+1)]
        results.append(extract_features(nearby,start,end,window))
    result = pd.concat([windows,pd.DataFrame(results)],axis=1)
    output_path.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(output_path,index=False)
    print(f'{output_path.name}: {result.shape[0]} windows, {result.shape[1]} columns')
    return result


def main():
    paths = sorted(WINDOW_DIR.glob('Participant_*_Windows.csv'))
    if not paths:
        raise FileNotFoundError(f'No window CSVs in {WINDOW_DIR}')
    for path in paths:
        participant = path.name.removesuffix('_Windows.csv')
        process_participant(SAMPLE_DIR / f'{participant}_GZ_AOI.csv',path,OUTPUT_DIR / f'{participant}_Features.csv')


if __name__ == '__main__':
    main()
