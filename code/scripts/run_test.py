import argparse

from _runner import execute_notebooks


NOTEBOOKS = (
	"01_translate_data_type.ipynb",
	"05_testing.ipynb",
	"06_Statistical_analysis.ipynb",
)


def main() -> None:
	parser = argparse.ArgumentParser(
		description="Run ground-truth testing and statistical analysis (mode 2)."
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
		flow="test",
		notebook_names=NOTEBOOKS,
		config_path=args.config,
		mode=2,
		executed_dir=args.executed_dir,
		kernel_name=args.kernel,
	)


if __name__ == "__main__":
	main()