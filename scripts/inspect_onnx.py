
from collections import Counter
from pathlib import Path

import onnx
from onnx import shape_inference


MODEL_PATH = Path("models/face_detection_yunet_2023mar.onnx")


def tensor_info(value_info):
    tensor = value_info.type.tensor_type

    shape = []
    for dim in tensor.shape.dim:
        shape.append(
            dim.dim_value if dim.dim_value > 0 else dim.dim_param or "dynamic"
        )

    return {
        "name": value_info.name,
        "shape": shape,
        "dtype": onnx.TensorProto.DataType.Name(tensor.elem_type),
    }


def main():
    model = onnx.load(MODEL_PATH)
    onnx.checker.check_model(model)

    print(f"Model: {MODEL_PATH}")
    print(f"ONNX IR version: {model.ir_version}")

    for opset in model.opset_import:
        print(f"Opset: {opset.domain or 'ai.onnx'} = {opset.version}")

    inferred = shape_inference.infer_shapes(model)

    print("\n=== INPUTS ===")
    for item in inferred.graph.input:
        print(tensor_info(item))

    print("\n=== OUTPUTS ===")
    for item in inferred.graph.output:
        print(tensor_info(item))

    print("\n=== OPERATORS ===")
    operators = Counter(node.op_type for node in model.graph.node)
    for name, count in sorted(operators.items()):
        print(f"{name}: {count}")

    print(f"\nTotal nodes: {len(model.graph.node)}")


if __name__ == "__main__":
    main()
