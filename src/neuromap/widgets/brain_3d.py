"""Interactive pure-QPainter 3D cortical hemisphere viewport (no VTK/OpenGL dependency).

Supports drag-to-orbit, scroll-to-zoom, Top-Down reset, Voltage / sLORETA / Pattern modes,
Heatmap & Electrodes toggles, and click-to-toggle electrode selection.
"""

from __future__ import annotations

import math
import numpy as np
from PyQt5.QtCore import QPointF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QMouseEvent, QPainter, QPen, QPolygonF, QWheelEvent
from PyQt5.QtWidgets import QWidget

from ..config import MONTAGE_2D_COORDS, UNIFIED_LUT_256
from ..decoder import PredictionResult
from ..engine import EEGRecording
from ..theme import get_palette


def _build_dual_hemisphere_mesh(n_lat: int = 16, n_lon: int = 24) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate procedural folded left & right cortical hemispheres (verts, normals, faces)."""
    verts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    offset = 0

    for side in (-1.0, 1.0):
        lat = np.linspace(0.0, math.pi, n_lat)
        lon = np.linspace(0.0, 2.0 * math.pi, n_lon, endpoint=False)
        llat, llon = np.meshgrid(lat, lon, indexing="ij")

        sx = np.sin(llat) * np.cos(llon)
        sy = np.sin(llat) * np.sin(llon)
        sz = np.cos(llat)

        # Cortical gyri/sulci folding relief
        fold = 0.045 * np.sin(7.0 * sx + 4.0 * sy) * np.cos(6.0 * sz + 3.0 * sy)
        # Flatten medial wall facing longitudinal fissure
        medial = (side * sx < -0.05).astype(np.float64)
        rx = sx * (0.48 - 0.14 * medial) + side * 0.36 + fold * sx
        ry = sy * 0.94 + fold * sy
        rz = sz * 0.62 + 0.04 + fold * sz

        v = np.stack([rx, ry, rz], axis=-1).reshape(-1, 3)
        verts_list.append(v)

        for i in range(n_lat - 1):
            for j in range(n_lon):
                jn = (j + 1) % n_lon
                a = offset + i * n_lon + j
                b = offset + i * n_lon + jn
                c = offset + (i + 1) * n_lon + jn
                d = offset + (i + 1) * n_lon + j
                faces_list.append(np.array([a, b, c], dtype=np.int32))
                faces_list.append(np.array([a, c, d], dtype=np.int32))
        offset += v.shape[0]

    verts = np.vstack(verts_list).astype(np.float64)
    faces = np.vstack(faces_list).astype(np.int32)

    # Approximate outward normals per vertex
    normals = np.zeros_like(verts)
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, faces[:, 0], fn)
    np.add.at(normals, faces[:, 1], fn)
    np.add.at(normals, faces[:, 2], fn)
    nlen = np.maximum(1e-9, np.linalg.norm(normals, axis=1, keepdims=True))
    normals /= nlen
    return verts, normals, faces


def _electrode_3d_pos(ch_name: str) -> np.ndarray | None:
    pos2d = MONTAGE_2D_COORDS.get(ch_name)
    if pos2d is None:
        return None
    x, y = pos2d
    r2 = x * x + y * y
    z = math.sqrt(max(0.05, 1.0 - min(0.95, r2 * 0.85))) * 0.66 + 0.08
    return np.array([x * 0.82, y * 0.94, z], dtype=np.float64)


class Brain3DWidget(QWidget):
    channel_toggled = pyqtSignal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self._verts, self._normals, self._faces = _build_dual_hemisphere_mesh(18, 24)
        self._face_centers = np.mean(self._verts[self._faces], axis=1)
        self._face_normals = np.mean(self._normals[self._faces], axis=1)
        fn_len = np.maximum(1e-9, np.linalg.norm(self._face_normals, axis=1, keepdims=True))
        self._face_normals /= fn_len

        self._yaw = 0.0
        self._pitch = 0.22  # crisp dorsal top-down perspective
        self._zoom = 1.0
        self._last_pos = None
        self._dragged = False

        self._recording: EEGRecording | None = None
        self._voltages_uv: np.ndarray | None = None
        self._prediction: PredictionResult | None = None
        self._selected: set[str] = set()
        self._vmax_uv = 55.0
        self._sqi_status: dict[str, str] = {}
        self._cortical_mode = "voltage"
        self._show_heatmap = True
        self._show_electrodes = True
        self._is_dark = True
        self._projected_electrodes: list[tuple[str, float, float, float]] = []

    def reset_top_down(self) -> None:
        self._yaw = 0.0
        self._pitch = 0.0
        self._zoom = 1.0
        self.update()

    def update_state(
        self,
        recording: EEGRecording,
        voltages_uv: np.ndarray,
        prediction: PredictionResult | None,
        selected_channels: list[str],
        vmax_uv: float,
        sqi_status_map: dict[str, str],
        cortical_mode: str,
        show_heatmap: bool,
        show_electrodes: bool,
        is_dark: bool,
    ) -> None:
        self._recording = recording
        self._voltages_uv = voltages_uv
        self._prediction = prediction
        self._selected = set(selected_channels)
        self._vmax_uv = max(5.0, float(vmax_uv))
        self._sqi_status = sqi_status_map
        self._cortical_mode = cortical_mode
        self._show_heatmap = show_heatmap
        self._show_electrodes = show_electrodes
        self._is_dark = is_dark
        self.update()

    def _rot_matrix(self) -> np.ndarray:
        cy, sy = math.cos(self._yaw), math.sin(self._yaw)
        cp, sp = math.cos(self._pitch), math.sin(self._pitch)
        rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
        rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
        return rx @ rz

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.LeftButton:
            self._last_pos = event.pos()
            self._dragged = False

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._last_pos is not None and (event.buttons() & Qt.LeftButton):
            dx = event.x() - self._last_pos.x()
            dy = event.y() - self._last_pos.y()
            if abs(dx) + abs(dy) > 2:
                self._dragged = True
            self._yaw += dx * 0.011
            self._pitch = max(-1.55, min(1.55, self._pitch + dy * 0.011))
            self._last_pos = event.pos()
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.LeftButton and not self._dragged and self._show_electrodes:
            best_ch: str | None = None
            best_d2 = 14.0 * 14.0
            for ch, px, py, _pz in self._projected_electrodes:
                d2 = (event.x() - px) ** 2 + (event.y() - py) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_ch = ch
            if best_ch:
                self.channel_toggled.emit(best_ch)
        self._last_pos = None

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y() / 120.0
        self._zoom = max(0.65, min(2.0, self._zoom + delta * 0.1))
        self.update()

    def _compute_face_values(self) -> np.ndarray | None:
        rec = self._recording
        volts = self._voltages_uv
        if rec is None or volts is None or not self._show_heatmap:
            return None

        if self._cortical_mode == "pattern" and self._prediction is not None:
            raw_vals = self._prediction.haufe_pattern
            scale = 1.0
        elif self._cortical_mode == "sloreta":
            raw_vals = np.abs(volts) * np.sign(volts)
            scale = self._vmax_uv * 0.72
        else:
            raw_vals = volts
            scale = self._vmax_uv

        valid_idx: list[int] = []
        valid_pos: list[np.ndarray] = []
        for idx, ch in enumerate(rec.channel_names):
            pos = _electrode_3d_pos(ch)
            if pos is not None and idx < raw_vals.size:
                valid_idx.append(idx)
                valid_pos.append(pos)
        if not valid_pos:
            return None

        pos_arr = np.vstack(valid_pos)
        vals = raw_vals[valid_idx].astype(np.float64)
        # Distance-weighted interpolation from electrode sites to mesh face centers
        diff = self._face_centers[:, np.newaxis, :] - pos_arr[np.newaxis, :, :]
        d2 = np.sum(diff * diff, axis=2) + 0.045
        w = 1.0 / (d2 * d2)
        w /= np.maximum(1e-9, np.sum(w, axis=1, keepdims=True))
        interp = w @ vals
        return np.clip((interp / max(1e-6, scale)) * 0.5 + 0.5, 0.0, 1.0)

    def paintEvent(self, _event) -> None:
        p = get_palette(self._is_dark)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        painter.fillRect(0, 0, w, h, QColor(p.bg))

        rot = self._rot_matrix()
        v_rot = self._verts @ rot.T
        n_rot = self._face_normals @ rot.T
        c_rot = self._face_centers @ rot.T

        scale = min(w, h) * 0.42 * self._zoom
        cx, cy = w * 0.5, h * 0.52
        light = np.array([0.28, -0.35, 0.89], dtype=np.float64)
        light /= np.linalg.norm(light)

        # Back-to-front painter's algorithm
        z_order = np.argsort(c_rot[:, 2])
        face_norms = self._compute_face_values()
        base_col = np.array([150, 158, 175], dtype=np.float64) if self._is_dark else np.array([196, 202, 214], dtype=np.float64)

        px = cx + v_rot[:, 0] * scale
        py = cy - v_rot[:, 1] * scale

        for fi in z_order:
            nz = n_rot[fi, 2]
            if nz < -0.12:
                continue
            shade = 0.36 + 0.64 * max(0.0, float(np.dot(n_rot[fi], light)))
            if face_norms is not None:
                rgb = UNIFIED_LUT_256[int(round(float(face_norms[fi]) * 255.0))][:3].astype(np.float64)
                col_rgb = rgb * 0.82 + base_col * 0.18
            else:
                col_rgb = base_col
            r = int(min(255, col_rgb[0] * shade))
            g = int(min(255, col_rgb[1] * shade))
            b = int(min(255, col_rgb[2] * shade))

            a, b_i, c_i = self._faces[fi]
            poly = QPolygonF([QPointF(px[a], py[a]), QPointF(px[b_i], py[b_i]), QPointF(px[c_i], py[c_i])])
            painter.setPen(QPen(QColor(r, g, b, 255), 0.6))
            painter.setBrush(QColor(r, g, b, 255))
            painter.drawPolygon(poly)

        # Draw electrodes on top of visible hemisphere
        self._projected_electrodes = []
        rec = self._recording
        if self._show_electrodes and rec is not None:
            font = QFont("Cascadia Mono", 7)
            font.setBold(True)
            painter.setFont(font)
            for ch in rec.channel_names:
                pos3 = _electrode_3d_pos(ch)
                if pos3 is None:
                    continue
                pr = rot @ pos3
                if pr[2] < -0.05:
                    continue
                ex = cx + pr[0] * scale
                ey = cy - pr[1] * scale
                self._projected_electrodes.append((ch, ex, ey, float(pr[2])))
                is_sel = ch in self._selected
                st = self._sqi_status.get(ch, "GOOD")
                if st == "BAD":
                    painter.setPen(QPen(QColor(p.bad), 1.8))
                    painter.setBrush(Qt.NoBrush)
                    painter.drawEllipse(int(ex - 7), int(ey - 7), 14, 14)
                if is_sel:
                    painter.setPen(QPen(QColor("#FFFFFF") if self._is_dark else QColor("#131314"), 1.5))
                    painter.setBrush(QColor(rec.channel_colors.get(ch, p.accent)))
                    painter.drawEllipse(int(ex - 4.5), int(ey - 4.5), 9, 9)
                    painter.setPen(QColor("#FFFFFF") if self._is_dark else QColor("#1F1F1F"))
                    painter.drawText(int(ex - 16), int(ey - 16), 32, 11, Qt.AlignCenter, ch)
                else:
                    painter.setPen(Qt.NoPen)
                    painter.setBrush(QColor(255, 255, 255, 190) if self._is_dark else QColor(20, 20, 25, 165))
                    painter.drawEllipse(int(ex - 2.2), int(ey - 2.2), 4, 4)

        # Subtle hint badge
        painter.setPen(QColor(p.text_muted))
        painter.setFont(QFont("Segoe UI", 8))
        mode_lbl = {"voltage": "Voltage Map", "sloreta": "sLORETA Proxy", "pattern": "Haufe Pattern"}.get(self._cortical_mode, "Voltage")
        painter.drawText(12, h - 18, w - 24, 14, Qt.AlignLeft, f"{mode_lbl} · Drag to orbit · Scroll to zoom · Click electrode")
