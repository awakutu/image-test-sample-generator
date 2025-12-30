"""
Image Test Sample Generator
Generates test images with various formats, dimensions, and sizes for QA testing.
"""

import argparse
import json
import sys
import tempfile
import zipfile
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

# ==========================================
# CONFIGURATION & CONSTANTS
# ==========================================

ZIP_FILENAME = "image_test_sample.zip"
DEFAULT_SIZE_LIMIT_MB = 2.0

# Hard safety cap to prevent accidental huge files (adjust if needed)
MAX_SIZE_LIMIT_MB = 50.0


class FileFormat(Enum):
    """Supported file formats for test generation."""

    JPEG = "JPEG"
    PNG = "PNG"
    WEBP = "WEBP"
    GIF = "GIF"
    SVG = "SVG"
    HEIC = "HEIC"  # mocked
    AVIF = "AVIF"  # mocked
    JXL = "JXL"  # mocked
    APNG = "APNG"  # mocked (PNG content)
    TXT = "TXT"


# Formats that will be mocked (content will be JPEG or PNG but extension differs)
MOCKED_JPEG_CONTENT = {FileFormat.HEIC, FileFormat.AVIF, FileFormat.JXL}
MOCKED_PNG_CONTENT = {FileFormat.APNG}

# ==========================================
# HELPER FUNCTIONS
# ==========================================


def ensure_zip_not_exists(zip_path: Path) -> None:
    """
    Validates zip filename & extension + checks if it already exists.
    - If already exists: exit early (as requested).
    - If extension not .zip: error (safety).
    """
    if zip_path.suffix.lower() != ".zip":
        raise ValueError(f"Output file must be .zip, got: {zip_path.name}")

    if zip_path.exists():
        # As requested: just validate it exists and do nothing
        print(f"ℹ️ ZIP already exists: {zip_path.name} (no changes made).")
        sys.exit(0)


def clamp_size_limit(limit_mb: float) -> float:
    """Clamp limit to a safe range."""
    if limit_mb <= 0:
        return DEFAULT_SIZE_LIMIT_MB
    return min(limit_mb, MAX_SIZE_LIMIT_MB)


def get_user_size_limit(default_limit: float = DEFAULT_SIZE_LIMIT_MB) -> float:
    """Prompts user for size limit in MB."""
    try:
        user_input = input(
            f"Enter maximum file size (MB) [default {default_limit}]: "
        ).strip()
        if not user_input:
            return default_limit

        limit = float(user_input)
        if limit <= 0:
            raise ValueError("Size limit must be positive")
        return limit

    except ValueError as e:
        print(f"Invalid input: {e}. Using default {default_limit} MB.")
        return default_limit


def create_svg_file(path: Path, width: int, height: int) -> None:
    """Creates a simple SVG file for testing."""
    svg_content = (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg">\n'
        f'  <rect width="{width}" height="{height}" fill="rgb(255,200,100)"/>\n'
        f'  <text x="50%" y="50%" text-anchor="middle" '
        f'font-size="20" fill="black">QA Test {width}x{height}</text>\n'
        f"</svg>"
    )
    path.write_text(svg_content, encoding="utf-8")


def create_random_raster_image(
    path: Path,
    save_format: str,
    width: int,
    height: int,
    rng: np.random.Generator,
) -> None:
    """Generates a random RGB raster image and saves using PIL."""
    img_data = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    img = Image.fromarray(img_data, mode="RGB")
    img.save(path, format=save_format)


def pad_file_to_size(path: Path, target_mb: float) -> None:
    """Pads a file to reach target size by appending null bytes."""
    target_bytes = int(target_mb * 1024 * 1024)
    current_size = path.stat().st_size
    if current_size < target_bytes:
        with open(path, "ab") as f:
            f.write(b"\0" * (target_bytes - current_size))


def resolve_save_format(format_enum: FileFormat) -> Tuple[Optional[str], str]:
    """
    Returns (pil_save_format, notes).
    pil_save_format is None for non-raster or manually written formats (SVG/TXT).
    """
    if format_enum == FileFormat.SVG:
        return None, "Vector SVG content"
    if format_enum == FileFormat.TXT:
        return None, "Plain text (not an image)"

    # Mocked formats
    if format_enum in MOCKED_JPEG_CONTENT:
        return "JPEG", f"MOCK: JPEG content with .{format_enum.value.lower()} extension"
    if format_enum in MOCKED_PNG_CONTENT:
        return (
            "PNG",
            f"MOCK: PNG content with .{format_enum.value.lower()} extension (not real APNG)",
        )

    # Real supported raster
    mapping = {
        FileFormat.JPEG: "JPEG",
        FileFormat.PNG: "PNG",
        FileFormat.GIF: "GIF",
        FileFormat.WEBP: "WEBP",
    }
    return mapping.get(format_enum, "JPEG"), "Raster image content"


def generate_test_file(
    out_dir: Path,
    filename: str,
    format_enum: FileFormat,
    rng: np.random.Generator,
    size_mb: Optional[float] = None,
    width: int = 100,
    height: int = 100,
) -> str:
    """
    Creates a file in out_dir. Returns notes about how it was generated.
    """
    file_path = out_dir / filename
    pil_format, notes = resolve_save_format(format_enum)

    if format_enum == FileFormat.TXT:
        file_path.write_text("This is a text file, not an image.", encoding="utf-8")

    elif format_enum == FileFormat.SVG:
        create_svg_file(file_path, width, height)

    else:
        create_random_raster_image(file_path, pil_format or "JPEG", width, height, rng)

    if size_mb is not None:
        pad_file_to_size(file_path, size_mb)
        notes += f" | padded to ~{size_mb:.2f} MB"

    return notes


# ==========================================
# SCENARIO GENERATION
# ==========================================


def scenario_expectations(format_enum: FileFormat, notes: str) -> Dict[str, str]:
    """
    Provides two expectations:
    - extension_only: system validates only extension / filename
    - signature_check: system validates magic bytes / MIME sniffing
    """
    if format_enum == FileFormat.TXT:
        return {
            "expected_extension_only": "Error: Unsupported format",
            "expected_signature_check": "Error: Unsupported format",
        }

    if format_enum in MOCKED_JPEG_CONTENT or format_enum in MOCKED_PNG_CONTENT:
        return {
            "expected_extension_only": "Success (if extension is allowed)",
            "expected_signature_check": "Error: Content/MIME mismatch (signature check should fail)",
        }

    return {
        "expected_extension_only": "Success",
        "expected_signature_check": "Success",
    }


def generate_scenarios(
    out_dir: Path, limit_mb: float, seed: Optional[int]
) -> List[Dict[str, Any]]:
    """Generates comprehensive test scenarios for image upload validation."""
    rng = np.random.default_rng(seed)
    scenarios: List[Dict[str, Any]] = []

    def add_case(
        group: str, desc: str, fname: str, fmt: FileFormat, notes: str
    ) -> None:
        exp = scenario_expectations(fmt, notes)
        scenarios.append(
            {
                "id": f"TC_{len(scenarios) + 1:03d}",
                "group": group,
                "description": desc,
                "file": fname,
                "format": fmt.value,
                "notes": notes,
                **exp,
            }
        )

    # --- 1. File Type Validation ---
    print("Generating file type validation tests...")
    valid_formats = [
        ("valid_small.jpg", FileFormat.JPEG, "Upload Valid JPG"),
        ("valid_png.png", FileFormat.PNG, "Upload Valid PNG"),
        ("valid_webp.webp", FileFormat.WEBP, "Upload Valid WebP"),
        ("valid_test.svg", FileFormat.SVG, "Upload SVG"),
        ("valid_test.gif", FileFormat.GIF, "Upload GIF (single-frame)"),
        ("valid_test.apng", FileFormat.APNG, "Upload APNG (MOCK: PNG content)"),
        ("valid_test.heic", FileFormat.HEIC, "Upload HEIC (MOCK: JPEG content)"),
        ("valid_test.avif", FileFormat.AVIF, "Upload AVIF (MOCK: JPEG content)"),
        ("valid_test.jxl", FileFormat.JXL, "Upload JXL (MOCK: JPEG content)"),
    ]

    for fname, fmt, desc in valid_formats:
        notes = generate_test_file(out_dir, fname, fmt, rng=rng, width=200, height=200)
        add_case("File Type", desc, fname, fmt, notes)

    # --- 2. Dimension & Ratio Validation ---
    print("Generating dimension and ratio tests...")
    dimension_configs = [
        ("dim_feed_square.jpg", 1080, 1080, "Feed Square (1:1)"),
        ("dim_feed_landscape.jpg", 1080, 566, "Feed Landscape (~1.91:1)"),
        ("dim_feed_portrait.jpg", 1080, 1350, "Feed Portrait (4:5)"),
        ("dim_video_feed_square.jpg", 600, 600, "Video Feed Square (1:1)"),
        ("dim_video_landscape.jpg", 600, 315, "Video Landscape (~1.91:1)"),
        ("dim_video_portrait.jpg", 600, 750, "Video Portrait (4:5)"),
        ("dim_story.jpg", 1080, 1920, "Story (9:16)"),
        ("dim_reels.jpg", 1080, 1920, "Reels (9:16)"),
        ("dim_profile.jpg", 320, 320, "Profile (Min 320x320)"),
    ]

    for fname, w, h, desc in dimension_configs:
        notes = generate_test_file(
            out_dir, fname, FileFormat.JPEG, rng=rng, width=w, height=h
        )
        add_case(
            "Dimension Check",
            f"Validate {desc} - {w}x{h}px",
            fname,
            FileFormat.JPEG,
            notes,
        )

    # --- 3. Size Boundary Testing ---
    print("Generating file size boundary tests...")
    safe_size = max(0.1, limit_mb - 0.05)
    oversize = limit_mb + 0.5

    notes = generate_test_file(
        out_dir, "boundary_safe.jpg", FileFormat.JPEG, rng=rng, size_mb=safe_size
    )
    add_case(
        "File Size",
        f"Boundary Size (~{safe_size:.2f} MB)",
        "boundary_safe.jpg",
        FileFormat.JPEG,
        notes,
    )

    notes = generate_test_file(
        out_dir, "invalid_oversize.jpg", FileFormat.JPEG, rng=rng, size_mb=oversize
    )
    add_case(
        "File Size",
        f"Oversize File (~{oversize:.2f} MB)",
        "invalid_oversize.jpg",
        FileFormat.JPEG,
        notes,
    )

    # --- 4. Invalid Format ---
    print("Generating invalid format tests...")
    notes = generate_test_file(out_dir, "invalid_format.txt", FileFormat.TXT, rng=rng)
    add_case(
        "Security",
        "Invalid File Type (TXT masquerading)",
        "invalid_format.txt",
        FileFormat.TXT,
        notes,
    )

    return scenarios


def save_zip_only(
    zip_name: str, scenarios: List[Dict[str, Any]], work_dir: Path
) -> None:
    """Writes manifest into work_dir and packs everything into one zip file."""
    json_path = work_dir / "test_scenarios.json"
    json_path.write_text(
        json.dumps(scenarios, indent=4, ensure_ascii=False), encoding="utf-8"
    )

    print(f"Creating ZIP archive: {zip_name}")
    with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as zipf:
        for file_path in work_dir.rglob("*"):
            if file_path.is_file():
                arcname = file_path.relative_to(work_dir)  # safe, relative path
                zipf.write(file_path, arcname=str(arcname))

    print(f"\n✓ [Success] Created '{zip_name}' with {len(scenarios)} test scenarios.")


# ==========================================
# CLI ARGUMENT PARSING
# ==========================================


def parse_arguments() -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate image test samples for QA testing (ZIP-only)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--limit",
        type=float,
        default=None,
        metavar="MB",
        help=f"Maximum file size limit in MB (default: {DEFAULT_SIZE_LIMIT_MB}, max: {MAX_SIZE_LIMIT_MB})",
    )

    parser.add_argument(
        "--no-input",
        action="store_true",
        help="Run without interactive prompts (use default values)",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducible images (optional)",
    )

    return parser.parse_args()


# ==========================================
# MAIN FUNCTION
# ==========================================


def main() -> None:
    print("=" * 50)
    print("IMAGE TEST SAMPLE GENERATOR (ZIP-only)")
    print("=" * 50)

    args = parse_arguments()

    zip_path = Path(ZIP_FILENAME)

    # 1) As requested: only validate ZIP exists, do not create folders.
    ensure_zip_not_exists(zip_path)

    # Determine size limit
    if args.limit is not None:
        limit_mb = clamp_size_limit(args.limit)
        print(
            f"Using size limit: {limit_mb} MB (from CLI, clamped max {MAX_SIZE_LIMIT_MB} MB)"
        )
    elif args.no_input:
        limit_mb = DEFAULT_SIZE_LIMIT_MB
        print(f"Using default size limit: {limit_mb} MB")
    else:
        limit_mb = clamp_size_limit(get_user_size_limit())

    print(f"\nGenerating test files with {limit_mb} MB size limit...")
    if args.seed is not None:
        print(f"Using RNG seed: {args.seed}")
    print("-" * 50)

    # 2) Generate into a temporary folder (auto-clean)
    with tempfile.TemporaryDirectory(prefix="image_test_samples_") as tmp:
        work_dir = Path(tmp)
        scenarios = generate_scenarios(work_dir, limit_mb=limit_mb, seed=args.seed)
        print("-" * 50)
        save_zip_only(ZIP_FILENAME, scenarios, work_dir)

    print("\n🎯 Ready for QA testing!")
    print(f"📦 Output: {ZIP_FILENAME}")


if __name__ == "__main__":
    main()
