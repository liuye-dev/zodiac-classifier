"""输入单张图片，输出前三个生肖候选和 softmax 分数。"""

import argparse
import json


from core.preprocessing import PROFILES
from core.predictor import predict, predict_both


def main():
    """读取命令行参数，对指定图片进行预测并输出前三个候选结果。"""
    parser = argparse.ArgumentParser(description=__doc__)

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--both", action="store_true", help="同时使用 ResNet50-02 和 VGG16-07"
    )
    mode.add_argument("--run-dir", help="含 config.json 和 best.pdparams 的实验目录")
    parser.add_argument("--image", required=True, help="待预测图片路径")
    parser.add_argument("--device", default="cpu", help="默认 cpu，可指定 gpu:0")
    parser.add_argument(
        "--input-profile", choices=PROFILES, help="指定图片读取方式，默认透明图合成白底"
    )
    args = parser.parse_args()

    if args.both:
        # 即使一个模型失败，也先打印另一个模型的结果。
        result = predict_both(
            args.image, device=args.device, profile=args.input_profile
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if any("error" in item for item in result.values()):
            raise SystemExit(1)
        return

    try:
        result = predict(args.run_dir, args.image, args.device, args.input_profile)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
