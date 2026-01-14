import csv
from pathlib import Path
import xml.etree.ElementTree as ET

# PAGE XML namespace
NS = {"pc": "http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15"}


def parse_points(points_str) :
    """
    Parse a string of points in the format "x1,y1 x2,y2 ..." into a list of (x, y) tuples.
    """
    if not points_str:
        return []
    pts = []
    for pair in points_str.split():
        x_str, y_str = pair.split(",")
        pts.append((float(x_str), float(y_str)))
    return pts


def polygon_contains_point(polygon, point):
    """Ray casting test; polygon must have at least 3 points."""
    if len(polygon) < 3:
        return False
    x, y = point
    inside = False
    j = len(polygon) - 1
    for i, (xi, yi) in enumerate(polygon):
        xj, yj = polygon[j]
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def polygon_centroid(polygon):
    """
    Calculate the centroid of a polygon defined by a list of (x, y) tuples.
    """
    if not polygon:
        return None
    xs, ys = zip(*polygon)
    return (sum(xs) / len(xs), sum(ys) / len(ys))


def extract_regions(gt_path):
    '''
    Extract text regions from the PAGE XML ground truth file.
    '''
    tree = ET.parse(gt_path)
    root = tree.getroot()
    regions = []
    for region in root.findall(".//pc:TextRegion", NS):
        region_id = region.get("id")
        coords_elem = region.find("pc:Coords", NS)
        points_attr = coords_elem.get("points") if coords_elem is not None else None
        polygon = parse_points(points_attr)
        entity = None
        prop = region.find("pc:Property[@key='entity']", NS)
        if prop is not None:
            entity = prop.get("value")
        regions.append(
            {
                "id": region_id or "",
                "entity": entity,
                "points_attr": points_attr or "",
                "polygon": polygon,
            }
        )
    return regions


def extract_words(ocr_path):
    """
    Extract words and their centroids from the PAGE XML OCR file.
    """
    print(f"Extracting words from {ocr_path.name}")
    tree = ET.parse(ocr_path)
    root = tree.getroot()
    words = []
    for word in root.findall(".//pc:Word", NS):
        coords_elem = word.find("pc:Coords", NS)
        points_attr = coords_elem.get("points") if coords_elem is not None else None
        polygon = parse_points(points_attr)
        centroid = polygon_centroid(polygon)
        text_elem = word.find("pc:TextEquiv/pc:Unicode", NS)
        text = text_elem.text if text_elem is not None else ""
        if centroid is None or not text:
            continue
        skiper = ['.', ',', ';', ':', '!', '?', '-', '_', '—', '(', ')', '[', ']', '{',
                '}', '"', "'", '«', '»', '“', '”', '‘', '’', '…', '/', '\\', '|', '@',
                    '#', '$', '%', '^', '&', '*', '+', '=', '<', '>', '~', '`', 'â', '€', '¢', '•', ' ', '■']
        char_count = 0
        for char in text:
            if char in skiper:
                char_count += 1
        if char_count >= len(text)*0.8 or text.strip() == '':
            # print(f"Rejected word: '{text}' with {char_count} skip characters out of {len(text)}")
            continue
        else:
            # print(f"Accepted word: '{text}' with {char_count} skip characters out of {len(text)}")
            # Replace the skiper characters with a space
            for char in skiper:
                text = text.replace(char, ' ')
            words.append({"text": text, "centroid": centroid})
    return words


def assign_text_to_regions(regions, words):
    """
    Assign text to regions based on word centroids falling within region polygons.
    
    :param regions: List of region dictionaries containing polygon information
    :param words: List of word dictionaries containing text and centroid information
    """
    word_list = list(words)
    for region in regions:
        polygon = region["polygon"]
        collected = []
        for word in word_list:
            centroid: Point = word["centroid"]  # type: ignore[index]
            if polygon_contains_point(polygon, centroid):
                collected.append(word["text"])  # type: ignore[index]
        region["text"] = " ".join(collected).strip()


def write_region_csv(regions, output_csv):
    """
    Write region information and assigned text to a CSV file.
    
    :param regions: List of region dictionaries containing text and polygon information
    :param output_csv: Path to the output CSV file
    """
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["region_id", "entity", "coords", "text"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for region in regions:
            writer.writerow(
                {
                    "region_id": region.get("id", ""),
                    "entity": region.get("entity") or "",
                    "coords": region.get("points_attr", ""),
                    "text": region.get("text", ""),
                }
            )


def process_pair(gt_path, ocr_path, output_csv):
    """
    Process a pair of ground truth and OCR XML files to extract regions, assign text, and write to CSV.
    
    :param gt_path: Path to the ground truth XML file
    :param ocr_path: Path to the OCR XML file
    :param output_csv: Path to the output CSV file
    """
    regions = extract_regions(gt_path)
    words = extract_words(ocr_path)
    assign_text_to_regions(regions, words)
    write_region_csv(regions, output_csv)
    print(f"Wrote {output_csv}")


def process_directory(gt_dir, ocr_dir=None, output_dir=None):
    """
    Process a directory of ground truth and OCR XML files to extract regions, assign text, and write to CSV files.
    
    :param gt_dir: Path to the directory containing ground truth XML files
    :param ocr_dir: Path to the directory containing OCR XML files (defaults to gt_dir if not provided)
    :param output_dir: Path to the directory to write output CSV files (defaults to gt_dir if not provided) 
    """
    ocr_dir = ocr_dir or gt_dir
    output_dir = output_dir or gt_dir
    for gt_file in gt_dir.glob("*_gt.xml"):
        stem = gt_file.stem.replace("_gt", "")
        ocr_file = (ocr_dir / f"{stem}_ocr.xml") if ocr_dir else gt_dir / f"{stem}_ocr.xml"
        if not ocr_file.exists():
            print(f"Skipping {gt_file.name}: missing {ocr_file.name}")
            continue
        output_csv = output_dir / f"{stem}.csv"
        process_pair(gt_file, ocr_file, output_csv)


if __name__ == "__main__":
    base_dir = Path(r"E:\15 - Fomration\OCR\XML")
    output = Path(r"E:\15 - Fomration\OCR\CSV_regions_with_text")
    process_directory(base_dir, output_dir=output)
