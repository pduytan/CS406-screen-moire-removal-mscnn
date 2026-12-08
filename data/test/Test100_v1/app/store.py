"""SQLite document repository. Assets are atomic, immutable and root-relative."""
import hashlib
import io
import json
import os
import sqlite3
import threading
import uuid
from contextlib import contextmanager, closing
from pathlib import Path
from datetime import datetime, timezone
from .cache import MemoryCache, file_stamp


def now():
    return datetime.now(timezone.utc).isoformat()


def uid(prefix):
    return prefix + uuid.uuid4().hex[:12]


def fullpath(value):
    """Use extended Windows paths internally without changing OS security settings."""
    path=Path(value).resolve()
    text=str(path)
    if os.name=='nt' and not text.startswith('\\\\?\\'):
        path=Path('\\\\?\\UNC\\'+text[2:] if text.startswith('\\\\') else '\\\\?\\'+text)
    return path


def digest(value):
    if not isinstance(value, bytes):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(value).hexdigest()


class Store:
    def __init__(self, root):
        self.root = fullpath(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.digest_cache = MemoryCache(limit=2048)
        self.fresh_validation = False
        self.db = self.root / 'state.sqlite3'
        with self.connect() as con:
            con.execute('PRAGMA journal_mode=WAL')
            con.execute('CREATE TABLE IF NOT EXISTS docs (id TEXT PRIMARY KEY, kind TEXT NOT NULL, project TEXT, data TEXT NOT NULL)')
            con.execute('CREATE INDEX IF NOT EXISTS docs_kind_project ON docs(kind,project)')

    @contextmanager
    def connect(self):
        con=sqlite3.connect(self.db, timeout=30)
        try:
            with con:
                yield con
        finally:
            con.close()

    def put(self, kind, doc, project=None):
        self.put_many([(kind,doc,project)])
        return doc

    def put_many(self, records):
        rows=[(doc['id'],kind,project or doc.get('project'),json.dumps(doc,ensure_ascii=False))
              for kind,doc,project in records]
        with self.lock,self.connect() as con:
            con.executemany('INSERT INTO docs VALUES (?,?,?,?) ON CONFLICT(id) DO UPDATE SET kind=excluded.kind, project=excluded.project, data=excluded.data',rows)

    def get(self, id, kind=None):
        with self.connect() as con:
            row = con.execute('SELECT kind,data FROM docs WHERE id=?', (id,)).fetchone()
        if not row or (kind and row[0] != kind):
            raise ValueError('Không tìm thấy bản ghi: ' + str(id))
        return json.loads(row[1])

    def all(self, kind, project=None):
        with self.connect() as con:
            rows = con.execute('SELECT data FROM docs WHERE kind=?' + (' AND project=?' if project else '') + ' ORDER BY rowid', (kind, project) if project else (kind,)).fetchall()
        return [json.loads(r[0]) for r in rows]

    def audit(self, project, action, detail):
        return self.put('audit', dict(id=uid('AUD'), project=project, time=now(), action=action, detail=detail))

    def path(self, rel):
        path = (self.root / rel).resolve()
        if not path.is_relative_to(self.root) or path == self.root:
            raise ValueError('Đường dẫn nằm ngoài thư mục dữ liệu')
        return path

    def asset(self, project, folder, data, suffix='.png'):
        rel = f'{project}/{folder}/{digest(data)}{suffix}'
        path = self.path(rel)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            # Keep staging names short: hash + UUID can exceed legacy Windows MAX_PATH
            # when a source ZIP is unpacked into a nested directory.
            temp = path.parent / ('.'+uuid.uuid4().hex[:12]+'.tmp')
            try:
                temp.write_bytes(data)
                os.replace(temp, path)
            finally:
                temp.unlink(missing_ok=True)
        return rel

    def image(self, project, folder, image):
        stream = io.BytesIO()
        image.save(stream, format='PNG')
        return self.asset(project, folder, stream.getvalue())

    def file_digest(self, rel):
        path = self.path(rel)
        stamp = file_stamp(path)
        def read():
            value = digest(path.read_bytes())
            if file_stamp(path) != stamp:
                raise ValueError('Tệp thay đổi trong khi kiểm checksum; thử lại')
            return value
        if self.fresh_validation:
            return read()
        return self.digest_cache.get(str(path), stamp, read, copy=False)

    def backup(self, target):
        with self.lock, self.connect() as src, closing(sqlite3.connect(target)) as dst:
            src.backup(dst)
