# Contributing

Thank you for looking. Code, benchmark results, clips that look bad and corrections to the documentation are all useful. Issues and pull requests are in English.

## Set up

You need an Apple silicon Mac, the Xcode command line tools and ffmpeg (`brew install ffmpeg`).

```bash
make && make test
tests/run.sh 1 5        # only the first five sources; ranges can run side by side
```

Read [docs/architecture.md](docs/architecture.md) first. It is short and says where everything is.

## The one rule

**The picture a decoder shows must equal the picture the encoder reconstructed, byte for byte.** If they differ, the error grows with every frame. `make test` checks this with ffmpeg on 21 difficult sources, each in every codec it suits. A change that breaks it cannot be merged, however fast it is.

If you touch a `.metal` file or `src/metal264.mm`, also run `make validate`. It repeats the tests under Metal's API and shader validation, which reports reads and writes outside a buffer that otherwise go unnoticed. Run it on a real Mac: on GitHub's virtual machines it fails for a reason we have not found yet, so CI does not run it.

## Measuring a change

```bash
make && make tools
build/metal264 clip.nv12 1920 1080 out.h264 --kbps 4500      # GPU and CPU time per frame
ffmpeg -i out.h264 -fps_mode passthrough -pix_fmt nv12 -f rawvideo out.nv12
build/quality clip.nv12 out.nv12 1920 1080                   # PSNR and SSIM
```

- Use `build/quality`, not ffmpeg's `psnr` and `ssim` filters: with raw input they can silently convert the colour range and report values about 10 dB too low.
- Compare quality at the same bitrate, or bitrate at the same quality.
- GPU clocks rise with load, so the time of a single stream says little about capacity. For throughput, run many processes at once.
- Do not commit video files. Say where the clip comes from, or use an ffmpeg test source.

## Pull requests

1. For anything larger than a fix, open an issue first so that nobody does the same work twice.
2. One change per pull request.
3. If you touch the encoder, include before and after numbers and your Mac model.
4. If you add syntax to the bitstream, add a test for it in `tests/run.sh`.
5. Comments say why, not what. Name the clause of the specification where it helps.
6. Commit messages follow [Conventional Commits](https://www.conventionalcommits.org): `feat:`, `fix:`, `perf:`, `docs:`, `test:`.

## Where code may come from

This project is MIT. **Do not copy or translate code from x264, cu264 or any other GPL project.** Reading them for ideas is fine; describe the idea in the pull request and write it yourself from the specification. The specifications are free downloads: [H.264](https://www.itu.int/rec/T-REC-H.264), [H.265](https://www.itu.int/rec/T-REC-H.265), [VP8](https://www.rfc-editor.org/rfc/rfc6386).

By opening a pull request you agree that your contribution is released under the MIT license.

## Conduct

Be kind and assume good intent. Criticize the code, not the person. Harassment of any kind gets you removed.
