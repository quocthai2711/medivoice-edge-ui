"""Save an explicitly selected Translate export as files on the RB3 itself."""
import errno
import hashlib
import os
import shutil
import tempfile
import zlib
from pathlib import Path
from typing import Literal
from zipfile import ZipFile

from fastapi import HTTPException, Request
from pydantic import BaseModel

from src.web.translation_audio import SESSION
from src.web.translation_audio_formats import RUN
from src.web.translation_audio_library import MODE_FOLDERS


class SaveLocal(BaseModel):
    session: str
    mode: Literal['single', 'conversation', 'longform']
    layout: Literal['turns', 'sequence', 'both'] = 'both'
    run: str | None = None
    transcript: bool = True
    include_unknown: bool = False


def matches(folder, members):
    if folder.is_symlink() or not folder.is_dir():
        return False
    for member in members:
        path = folder / member.filename
        if path.resolve() != path or not path.is_file() or path.stat().st_size != member.file_size:
            return False
        crc = 0
        with path.open('rb') as existing:
            while chunk := existing.read(262144):
                crc = zlib.crc32(chunk, crc)
        if crc != member.CRC:
            return False
    return True


def save_local(audio, selection):
    if audio.library_root is None:
        raise ValueError('Chức năng này cần chạy trên RB3.')
    if not SESSION.fullmatch(selection.session) or (selection.run and not RUN.fullmatch(selection.run)):
        raise ValueError('Mã phiên hoặc lần ghi không hợp lệ.')
    if selection.include_unknown and selection.run:
        raise ValueError('Chỉ chọn lượt cũ chưa rõ chế độ khi xuất theo cả phiên.')
    root = Path(audio.library_root).resolve()
    folder = root / MODE_FOLDERS[selection.mode]
    if folder.resolve() != folder:
        raise ValueError('Đường dẫn thư mục WAV trên bo đã thay đổi.')
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.dang-luu-', dir=folder) as temporary:
        tmp = Path(temporary)
        archive_path = tmp / 'export.zip'
        rev = audio.export(selection.session, archive_path, snapshot_dir=audio.root,
                           layout=selection.layout, transcript=selection.transcript, run=selection.run,
                           mode=selection.mode, include_unknown=selection.include_unknown)
        with ZipFile(archive_path) as archive:
            stem = archive.comment.decode('ascii')
            if not stem.startswith('MediVoice_') or not all(c.isalnum() or c in '_+-' for c in stem):
                raise ValueError('Tên gói WAV không hợp lệ.')
            variant = hashlib.sha256(f'{rev}/{selection.transcript}/{selection.include_unknown}'.encode()).hexdigest()[:8]
            stem = f'{stem}_{variant}'
            members = [member for member in archive.infolist() if not member.is_dir()]
            count = sum(member.filename.endswith('.wav') for member in members)
            if not count:
                raise ValueError('Phạm vi đã chọn chưa có WAV.')
            stage = tmp / 'files'
            stage.mkdir(mode=0o700)
            for member in members:
                relative = Path(member.filename)
                if relative.is_absolute() or '..' in relative.parts:
                    raise ValueError('Đường dẫn tệp xuất không hợp lệ.')
            suffix = 1
            while True:
                destination = folder / (stem if suffix == 1 else f'{stem}__v{suffix}')
                if destination.exists() or destination.is_symlink():
                    if matches(destination, members):
                        return {'path':str(destination), 'files':count}
                    suffix += 1
                    continue
                if not any(stage.iterdir()):
                    for member in members:
                        path = stage / member.filename
                        path.parent.mkdir(parents=True, exist_ok=True)
                        with archive.open(member) as source, path.open('xb') as out:
                            shutil.copyfileobj(source, out, 262144)
                try:
                    os.rename(stage, destination)
                    return {'path':str(destination), 'files':count}
                except OSError as exc:
                    if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                        raise


def register(app, be):
    @app.post('/api/translation-audio/save-local')
    def save(request: Request, selection: SaveLocal):
        if request.headers.get('sec-fetch-site') == 'cross-site':
            raise HTTPException(403, 'Mở chức năng lưu WAV trực tiếp trong MediVoice.')
        try:
            return save_local(be().translation_audio, selection)
        except KeyError:
            raise HTTPException(404, 'Không tìm thấy lượt thuộc chế độ đã chọn trong phiên này.') from None
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None
        except OSError as exc:
            if exc.errno == errno.ENOSPC:
                raise HTTPException(507, 'Bo đã hết dung lượng để lưu WAV.') from None
            raise
