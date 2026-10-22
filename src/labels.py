"""Class definitions for the two tasks.

The order of the dictionaries defines the column order of the label CSVs
(first 25 columns = event multi-hot vector) and of the output CSVs.
"""

EVENT_CLASSES = {
    'people talking': 0,
    'children': 1,
    'breathing': 2,
    'people walking': 3,
    'bird singing': 4,
    'wind blowing': 5,
    'large vehicle': 6,
    'car': 7,
    'cupboard': 8,
    'drawer': 9,
    'washing dishes': 10,
    'cutlery': 11,
    'water tap running': 12,
    'keyboard typing': 13,
    'fan': 14,
    '(object) snapping': 15,
    'glass jingling': 16,
    '(object) banging': 17,
    '(object) impact': 18,
    'brakes squeaking': 19,
    'mouse wheeling': 20,
    'mouse clicking': 21,
    '(object) squeaking': 22,
    '(object) rustling': 23,
    'dishes': 24,
}

SCENE_CLASSES = {
    'home': 0,
    'office': 1,
    'city_center': 2,
    'residential_area': 3,
}

N_EVENTS = len(EVENT_CLASSES)
N_SCENES = len(SCENE_CLASSES)

EVENT_COLUMNS = [k for k, _ in sorted(EVENT_CLASSES.items(), key=lambda x: x[1])]
SCENE_COLUMNS = [k for k, _ in sorted(SCENE_CLASSES.items(), key=lambda x: x[1])]
