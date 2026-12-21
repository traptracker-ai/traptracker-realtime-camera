"""
CSV exports of a project's processed images, for analysis tools such as TrapTracker Warrant.

Two files, with the same columns as a Trap Tracker Offline Processor run so the same import
presets work:

  detections.csv  one row per detection (what the model found)
  frames.csv      one row per image processed, INCLUDING images with no detections
                  (where the model looked: its effort). Absence and occupancy analyses need
                  this, because "nothing detected" means something only if the image was examined.

Both add three columns at the end: `camera` (the camera subfolder the image arrived in),
`received_at_utc` (when the app received it) and `time_source`, which says where
`datetime_original`, the capture time, came from:
  exif       the image's own EXIF DateTimeOriginal (or DateTime);
  file name  the camera's capture time in the file name. The app names stored images
             <processed>_<received>_<nn>_<capture>.jpg, so this is the LAST 17-digit timestamp
             (YYYYMMDDHHMMSSmmm), never the first two, which are processing and receiving times;
  (empty)    neither: datetime_original is left empty rather than filled with the receiving time.
Images the app could not read are never stored, so they appear in neither file.
"""
import csv
import io
import os
import re

from PIL import Image

from .models import Detection, ImageItem

DETECTION_FIELDS = [
    'filename', 'source_type', 'species', 'class_id', 'confidence',
    'detector_class', 'detector_confidence',
    'x1', 'y1', 'x2', 'y2',
    'datetime_original', 'video_file', 'frame_number', 'timestamp_seconds',
    'source_path', 'camera', 'received_at_utc', 'time_source',
]
FRAME_FIELDS = [
    'filename', 'source_type', 'status', 'n_detections', 'species', 'max_confidence',
    'datetime_original', 'video_file', 'frame_number', 'timestamp_seconds', 'source_path', 'error',
    'camera', 'received_at_utc', 'time_source',
]

_EXIF_IFD = 0x8769
_DATETIME_ORIGINAL = 36867
_DATETIME = 306


def exif_datetime(path):
    """Capture time as 'YYYY:MM:DD HH:MM:SS' (the EXIF format the Offline Processor writes), or ''."""
    if not path or not os.path.exists(path):
        return ''
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            value = exif.get_ifd(_EXIF_IFD).get(_DATETIME_ORIGINAL) or exif.get(_DATETIME) or ''
        return str(value).strip().strip('\x00')
    except Exception:  # noqa: BLE001 - a bad header must not break the export
        return ''


_STAMP = re.compile(r'(?<!\d)(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})\d{3}(?!\d)')


def name_datetime(name):
    """Capture time from the last YYYYMMDDHHMMSSmmm stamp in a file name, as 'YYYY:MM:DD HH:MM:SS', or ''."""
    found = _STAMP.findall(os.path.basename(name or ''))
    if not found:
        return ''
    y, mo, d, h, mi, s = found[-1]
    if not (1990 <= int(y) <= 2100 and 1 <= int(mo) <= 12 and 1 <= int(d) <= 31 and int(h) < 24 and int(mi) < 60
            and int(s) < 60):
        return ''
    return f'{y}:{mo}:{d} {h}:{mi}:{s}'


def capture_time(img):
    """(capture time, where it came from)."""
    dt = exif_datetime(img.full_path)
    if dt:
        return dt, 'exif'
    dt = name_datetime(img.file_name)
    return (dt, 'file name') if dt else ('', '')


def _received(img):
    return img.received_at_utc.strftime('%Y-%m-%d %H:%M:%S') if img.received_at_utc else ''


def _rows(s, project_id):
    """(image, detections, capture time) for every processed image, oldest first."""
    images = (s.query(ImageItem)
              .filter(ImageItem.project_id == project_id, ImageItem.processed_at_utc.isnot(None))
              .order_by(ImageItem.received_at_utc, ImageItem.id))
    for img in images.yield_per(500):
        dets = (s.query(Detection).filter_by(image_item_id=img.id)
                .order_by(Detection.confidence.desc()).all())
        yield (img, dets) + capture_time(img)


def detections_csv(s, project_id):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=DETECTION_FIELDS)
    w.writeheader()
    for img, dets, dt, src in _rows(s, project_id):
        for d in dets:
            w.writerow({
                'filename': img.file_name, 'source_type': 'image', 'species': d.label, 'class_id': '',
                'confidence': round(d.confidence or 0.0, 6),
                'detector_class': d.detector_label or '',
                'detector_confidence': '' if d.detector_confidence is None else round(d.detector_confidence, 6),
                'x1': round(d.x1, 2), 'y1': round(d.y1, 2), 'x2': round(d.x2, 2), 'y2': round(d.y2, 2),
                'datetime_original': dt, 'video_file': '', 'frame_number': '', 'timestamp_seconds': '',
                'source_path': img.full_path, 'camera': img.camera_name or '', 'received_at_utc': _received(img),
                'time_source': src,
            })
    return buf.getvalue()


def frames_csv(s, project_id):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=FRAME_FIELDS)
    w.writeheader()
    for img, dets, dt, src in _rows(s, project_id):
        species = sorted({d.label for d in dets if d.label})
        w.writerow({
            'filename': img.file_name, 'source_type': 'image', 'status': 'ok', 'n_detections': len(dets),
            'species': ';'.join(species),
            'max_confidence': round(max(d.confidence for d in dets), 6) if dets else '',
            'datetime_original': dt, 'video_file': '', 'frame_number': '', 'timestamp_seconds': '',
            'source_path': img.full_path, 'error': '', 'camera': img.camera_name or '',
            'received_at_utc': _received(img), 'time_source': src,
        })
    return buf.getvalue()
