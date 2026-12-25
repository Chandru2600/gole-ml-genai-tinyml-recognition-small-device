"""Predict the ten official reference images using the shipped model."""
from pathlib import Path
import csv
import sys
import numpy as np
from PIL import Image
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    from tensorflow.lite import Interpreter

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'src'))
from common import normalise_glyph

def run():
    engine = Interpreter(model_path=str(here.parent / 'models/gole_tiny_int8.tflite'))
    engine.allocate_tensors()
    inp, = engine.get_input_details()
    outputs = {x['name'].rsplit(':',1)[-1]: x['index'] for x in engine.get_output_details()}
    scale, zero = inp['quantization']
    records = []
    for path in sorted((here / 'glyphs').glob('*.png')):
        with Image.open(path) as im:
            x = normalise_glyph(np.asarray(im.convert('L')))
        raw = np.rint(x/scale+zero).clip(-128,127).astype(np.int8)
        engine.set_tensor(inp['index'],raw.reshape(inp['shape']))
        engine.invoke()
        result = ''.join(str(engine.get_tensor(outputs[k]).argmax()) for k in ('0','1'))
        expected = path.stem.split('_')[-1]
        records.append((path.name, expected, result, expected==result))
    with (here/'predictions.csv').open('w', newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['file','expected','predicted','correct'])
        writer.writerows(records)
    print(sum(row[-1] for row in records), 'correct out of',len(records))
    if len(records)!=10 or not all(row[-1] for row in records):
        raise SystemExit(1)
if __name__ == '__main__':
    run()
