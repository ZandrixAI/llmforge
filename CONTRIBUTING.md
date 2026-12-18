# Contributing to LLMForge

We want to make contributing to this project as easy and transparent as
possible.

## Pull Requests

1. Branch off `dev` and open your pull request against `dev`.
   `main` is the released version and only changes at a release.
2. Fork and submit pull requests to the repo.
3. If you've added code that should be tested, add tests.
4. Every PR should have passing tests and at least one review.
5. There is no pre-commit setup in this repo today. Lint config
   (ruff) lives in `pyproject.toml`; if you have the dev extras
   installed (`pip install -e ".[dev]"`) you can run `ruff check .`.
   The test suite is the gate that matters:

   ```bash
   python -m unittest discover -s tests
   ```

## Issues

We use GitHub issues to track public bugs. Please ensure your description is
clear and has sufficient instructions to be able to reproduce the issue.

## License

By contributing to LLMForge, you agree that your contributions will be licensed
under the LICENSE file in the root directory of this source tree.

## Adding New Models

Below are some tips to port LLMs available on Hugging Face to LLMForge.

From this directory, do an editable install:

```shell
pip install -e .
```

Then check if the model has weights in the
[safetensors](https://huggingface.co/docs/safetensors/index) format. If not
[follow instructions](https://huggingface.co/spaces/safetensors/convert) to
convert it.

After that, add the model file to the
[`llmforge/models`](https://github.com/ZandrixLabs/llmforge/tree/main/llmforge/models)
directory. You can see other examples there. We recommend starting from a model
that is similar to the model you are porting.

Make sure the name of the new model file is the same as the `model_type` in the
`config.json`, for example
[starcoder2](https://huggingface.co/bigcode/starcoder2-7b/blob/main/config.json#L17).

To determine the model layer names, we suggest either:

- Refer to the Transformers implementation if you are familiar with the
  codebase.
- Load the model weights and check the weight names which will tell you about
  the model structure.
- Look at the names of the weights by inspecting `model.safetensors.index.json`
  in the Hugging Face repo.

To add LoRA support edit
[`llmforge/tuner/utils.py`](https://github.com/ZandrixLabs/llmforge/blob/main/llmforge/tuner/utils.py#L27-L60)

Finally, add a test for the new model type to the [model
tests](https://github.com/ZandrixLabs/llmforge/blob/main/tests/test_models.py).

You can run the tests with:

```shell
python -m unittest discover -s tests
```

## Contributors

Your contributions will be automatically acknowledged! Once your Pull Request is merged, your name will appear on the contributors page (`docs/includes/contributors.md`) in our documentation.

To be listed:
1. Fork the repository
2. Make your contributions
3. Submit a Pull Request

After merging, run `python scripts/generate_contributors.py` or the GitHub Actions workflow will automatically update the contributors list.
