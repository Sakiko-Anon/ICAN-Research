# video_01 full MoCap | 20261210-video01-mocap-full-r01

Objective: run 186-frame torso and left-arm MoCap, export a non-filled observed-only BBox and separately flagged finite downstream conditioning, and verify both DancingBox MoGen and Box2UniMate_A without generation. 371 original frames at 30 Hz; 186 points at 15 Hz, original indices S=2M. No Pi3 or MoCapAnything V2 rerun unless Pi3 is corrupt. r03 segment IDs are references, not full-clip observations.

1. Preflight SHA256, archive members, frames, pointmaps, coordinate/parameter fields, and source timeline. Original sources read only.
2. SAM2.1 Hiera Large baseline then anchor correction, both objects separate with visibility flags. No copied r03 coverage, hard exclusivity, or crop-based fix.
3. Full-sequence CoTracker3 after physical identity check; same 2% query density as historical, record memory failures, split queries then stateful fallback if needed; no guessed active tracks.
4. Produce original/raw/clean BBox, semantic order and validity/provenance, audit M147 and M167. Do not treat BBox track continuity or runnable code as proof of metric accuracy.
5. Verify MoGen input length/torso/normalizer; verify X-Bot 52 positive weights and native condition input, no full animation generation. Keep experimental outputs until owner acceptance; do not push external services.

