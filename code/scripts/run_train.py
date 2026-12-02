import argparse

from _runner import execute_notebooks


NOTEBOOKS = (
	"01_translate_data_type.ipynb",
	"02_image_preprocessing.ipynb",
	"03_ROI_model_training.ipynb",
	"04_Landmark_model_training.ipynb",
)


def main() -> None:
	parser = argparse.ArgumentParser(
		description="Run training preparation, ROI training, and landmark training."
	)
	parser.add_argument("--config", default="configs/paths.yaml")
	parser.add_argument("--executed-dir", default="executed")
	parser.add_argument(
		"--kernel",
		default=None,
		help="Notebook kernel name; defaults to each notebook's kernelspec.",
	)
	args = parser.parse_args()

	execute_notebooks(
		flow="train",
		notebook_names=NOTEBOOKS,
		config_path=args.config,
		mode=1,
		executed_dir=args.executed_dir,
		kernel_name=args.kernel,
	)


if __name__ == "__main__":
	main()
