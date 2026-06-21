import json
import gzip
import numpy as np
import cv2

# Dealing with Python relative import issues
import sys
import os
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))
from video_processing.utils.utils_math import line_line_intersection_batch

def format_and_store_json(detected_frames, total_frames, frame_width, frame_height, save_dir):
    keys = list(detected_frames.keys())
    
    # Find first frame with fretboard data to get info
    fretboard_frame = None
    for key in sorted(keys):
        result = detected_frames[key]
        # Handle both tuple format (old) and dict format (new)
        if isinstance(result, dict):
            fretboard = result.get('fretboard')
        else:
            fretboard = result[0] if len(result) > 0 else None
        
        if fretboard is not None:
            fretboard_frame = fretboard
            break
    
    # If no fretboard data found, skip saving JSON (only save pickle)
    if fretboard_frame is None:
        print("Warning: No fretboard data found in detected_frames. Skipping JSON export.")
        return
    
    data = {
        "info": {
            "number_of_frames": total_frames,
            "width": frame_width,
            "height": frame_height,
            "number_of_frets": fretboard_frame.frets.shape[0],
            "number_of_strings": fretboard_frame.strings.shape[0]
        },
        "annotations_fretboard": []
    }
    
    for key in keys:
        result = detected_frames[key]
        # Handle both tuple format (old) and dict format (new)
        if isinstance(result, dict):
            fretboard = result.get('fretboard')
        else:
            fretboard = result[0] if len(result) > 0 else None
        
        # Skip frames without fretboard data
        if fretboard is None:
            continue
        
        # make sure strings[0] is at the top
        if fretboard.strings[0][0] < fretboard.strings[1][0]:
            strings = fretboard.strings
        else:
            strings = fretboard.strings[[1, 0]]
        
        # make sure frets[0] is at the right-most
        if fretboard.frets[0][0] < fretboard.frets[-1][0]:
            frets = fretboard.frets[::-1]
        else:
            frets = fretboard.frets
        
        keypoints_top = line_line_intersection_batch(frets, strings[0])
        keypoints_bottom = line_line_intersection_batch(frets, strings[1])

        keypoints = np.zeros((2*frets.shape[0], 2))
        keypoints[0::2, :] = keypoints_top
        keypoints[1::2, :] = keypoints_bottom

        annotation = {
            "frame": key,
            "keypoints": keypoints.astype(int).tolist(),
            "oriented_bb": fretboard.oriented_bb
        }
        data["annotations_fretboard"].append(annotation)
    
    # Only save if there are annotations
    if len(data["annotations_fretboard"]) > 0:
        output_path = str(save_dir / "annotations.json.gz")
        with gzip.open(output_path, 'wt', encoding='UTF-8') as zipfile:
            json.dump(data, zipfile)
        
        print(f"COCO JSON file with annotations saved to {output_path}")
    else:
        print("Warning: No fretboard annotations to save. Skipping JSON export.")

def resize_with_aspect(frame, max_size):
    h, w = frame.shape[:2]
    scale = min(max_size[1] / w, max_size[0] / h)
    return cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA), scale
