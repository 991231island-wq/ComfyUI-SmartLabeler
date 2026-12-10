# Validation scope / 验证范围

This is an experimental snapshot of the independently installed Windows node used for the recorded October 2026 checks. Publishing it does not establish compatibility with every subsequent ComfyUI version.

## Recorded checks

- The v4/continuation repair work recorded 51 passing behavior and numerical checks.
- A cold geometry regression for side_03 produced 182 cells and Dense output.
- The product input decoded by ComfyUI produced 180 valid cells; ambiguous merged intervals remained explicitly ambiguous rather than becoming direct observations.
- The running node used `near-line-association-v4`, `cold-start-v1` and `active-set-resume-v1`.
- Interaction checks exercised dragging, wheel resizing, cancel, reset and one confirmation; the product scene reused its matching geometry cache.
- Saved RGB composites and same-size RGBA layers aligned on re-overlay within one 8-bit channel level in the recorded examples.
- The publication step preserves the installed runtime source byte-for-byte. Packaging syntax, import, file scope and hashes are checked separately; it does not rerun or replace the complete cold algorithm checks.

## Known limitations

- Visual acceptance is separate from algorithm execution. Prior corner bulges were not comprehensively resolved; local waviness or contour mismatch may remain.
- Close lines, merged colors, occlusion, JPEG decoding differences and ambiguous endpoints can still cause failure or require manual input review.
- Height alignment is a scale-and-center transform, not shape registration. It cannot correct different crops or different bottle proportions.
- Only Windows/Python 3.12 with the recorded ComfyUI/frontend baseline was exercised. Current or other versions and platforms are unverified.
- The preview requires a successful scene. Service restarts invalidate in-memory scenes; rerun the workflow. Browser WebGL availability can affect responsiveness; server preview is the fallback.
- No batch processing or automatic grid annotation is supplied.
- No user effect acceptance is implied by a safe mesh, cache hit or successful execution.

以上记录来自此前实际验证，公开打包不等于重新完成所有冷启动或所有图片验证。当前仍需人工判断鼓包、波浪、瓶型对齐和最终贴标效果；程序成功不替代人工验收。未验证平台、版本和输入不宣称支持。
