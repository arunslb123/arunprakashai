"""python timed.py <folder>: a copy of kokoro-v1.0.onnx that also gives out how long each sound lasts. See ../README.md."""
import sys, onnx
from onnx import TensorProto, helper

folder = sys.argv[1]; model = onnx.load(f'{folder}/kokoro-v1.0.onnx')
model.graph.node.append(helper.make_node('Cast', ['/encoder/Clip_output_0'], ['duration'], to=TensorProto.INT64, name='dur'))
model.graph.output.append(helper.make_tensor_value_info('duration', TensorProto.INT64, None))
onnx.save(model, f'{folder}/kokoro-timed.onnx')
