import argparse

from _runner import execute_notebooks, resolve_user_path


def main() -> None:
	parser = argparse.ArgumentParser(
		description="Run blind prediction on a full-resolution image directory (mode 3)."
	)
	parser.add_argument("--input", required=True, help="Folder containing full-resolution images.")
	parser.add_argument(
		"--output",
		default=None,
		help="Prediction output root (default: <input parent>/pipeline_output).",
	)
	parser.add_argument("--config", default="configs/paths.yaml")
	parser.add_argument("--executed-dir", default="executed")
	parser.add_argument(
		"--kernel",
		default=None,
		help="Notebook kernel name; defaults to the notebook's kernelspec.",
	)
	parser.add_argument(
		"--overwrite",
		action="store_true",
		help="Allow writing prediction artifacts into a non-empty output directory.",
	)
	args = parser.parse_args()

	input_dir = resolve_user_path(args.input)
	if not input_dir.is_dir():
		parser.error(f"Input image directory does not exist: {input_dir}")

	output_dir = (
		resolve_user_path(args.output)
		if args.output
		else input_dir.parent / "pipeline_output"
	)
	output_is_nonempty = output_dir.exists() and (
		not output_dir.is_dir() or any(output_dir.iterdir())
	)
	if output_is_nonempty and not args.overwrite:
		parser.error(
			f"Output directory is not empty: {output_dir}. "
			"Choose another --output path or pass --overwrite."
		)

	execute_notebooks(
		flow="predict",
		notebook_names=("05_testing.ipynb",),
		config_path=args.config,
		mode=3,
		executed_dir=args.executed_dir,
		kernel_name=args.kernel,
		environment={
			"PIPELINE_INPUT_DIR": str(input_dir),
			"PIPELINE_OUTPUT_DIR": str(output_dir),
			"PIPELINE_HAS_GROUND_TRUTH": "0",
		},
	)


if __name__ == "__main__":
	main()
