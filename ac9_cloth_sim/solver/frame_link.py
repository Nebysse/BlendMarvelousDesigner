# SPDX-License-Identifier: GPL-3.0-or-later
"""Local latest-frame channel. One writer, one reader, Windows x64 only.
The parent owns the mapping. The shared sequence is an aligned atomic uint64;
the writer publishes after completing its inactive slot. Reader copies before
re-checking the counter. No Blender object points into the mapping."""
import mmap
import os
import uuid
import struct
import numpy as np

ENV = 'ZHILAN_FRAME_BUFFER'
HEADER = 64

class FrameLink:
    def __init__(self, n, name):
        self.n = n
        self.name = name
        self.width = 12*n
        self.map = mmap.mmap(-1, HEADER + 2*self.width, tagname=name)
        self.counter = np.ndarray((1,), np.uint64, buffer=self.map)
        self.buf = np.ndarray((2,n,3), np.float32, buffer=self.map, offset=HEADER)

    def close(self):
        self.counter = self.buf = None
        self.map.close()

    def write(self, index, co):
        # The count of publications differs from the simulation frame number.
        ticket = (index << 1) | (1 - (int(self.counter[0]) & 1))
        self.buf[ticket & 1] = co
        self.counter[0] = ticket

    @property
    def frame(self):
        return int(self.counter[0]) >> 1

    def read(self, last_frame):
        stamp = int(self.counter[0])
        if stamp >> 1 <= last_frame:
            return last_frame, None
        xyz = self.buf[stamp & 1].copy()
        if int(self.counter[0]) != stamp:
            return last_frame, None
        return stamp >> 1, xyz

def create(n, env):
    env.pop(ENV, None)
    if os.name != 'nt' or n<=0 or n>5000000:
        return None
    name = 'Local\\ZhiLan_' + uuid.uuid4().hex
    try:
        link = FrameLink(n,name)
    except (MemoryError,OSError,ValueError,OverflowError):
        return None
    struct.pack_into('<8sQ',link.map,8,b'ZhiLan01',n)
    env[ENV] = name
    return link

def connect(n):
    name = os.environ.get(ENV)
    if not name or os.name!='nt' or not name.startswith('Local\\ZhiLan_'):
        return None
    try:
        link = FrameLink(n,name)
        if struct.unpack_from('<8sQ',link.map,8) == (b'ZhiLan01', n):
            return link
        link.close()
    except (MemoryError,OSError,ValueError,OverflowError):
        pass
    return None
