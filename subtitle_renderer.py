#!/usr/bin/env python3
"""
Server-side canvas karaoke video renderer.
Renders karaoke subtitles on video frames using OpenCV and PIL.
"""

import os

# Disable hardware acceleration for FFmpeg backend to fix AV1 decoding issues
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "hwaccel;none"

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from pathlib import Path
import json
import subprocess
from datetime import datetime
from typing import List, Dict, Tuple, Optional
import logging
from subtitle_effects import SubtitleEffects

logger = logging.getLogger(__name__)

# Utility functions
def to_float(val, default=0.0):
    try:
        if val is None or str(val).strip() == "": return default
        return float(val)
    except: return default

def to_int(val, default=0):
    try:
        if val is None or str(val).strip() == "": return default
        return int(float(val))
    except: return default


class UniversalSubtitleRenderer:
    """Universal renderer for all subtitle styles (standard and karaoke)."""

    def __init__(self, video_path: str, word_timestamps: List[Dict], settings: Dict, formatting: Dict = None):
        """
        Initialize the renderer.
        """
        self.video_path = Path(video_path)
        self.word_timestamps = word_timestamps or []
        self.settings = settings
        self.formatting = formatting or {}
        
        # Initialize effects handler
        self.effects = SubtitleEffects(settings)

        # Video properties
        self.cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)
        if hasattr(cv2, 'CAP_PROP_HW_ACCELERATION'):
            self.cap.set(cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE)
        
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(str(video_path))

        self.fps = 30.0 # Force 30.0 for internal math
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Rendering settings (always 1080x1920 vertical)
        self.output_width = 1080
        self.output_height = 1920
        
        # Scale factors relative to 1080x1920 logical canvas
        self.scale_x = 1.0
        self.scale_y = 1.0
        
        # Pixel-to-Point Correction: PIL fonts use 72 DPI (Points), Browsers use 96 DPI (Pixels).
        # To make "Size 80" in the browser match "Size 80" in PIL, we use 72/96 = 0.75.
        self.pixel_to_pt = 0.75
        
        def get_val(keys, default):
            if isinstance(keys, str): keys = [keys]
            for k in keys:
                v = settings.get(k)
                if v is not None and str(v).strip() != "":
                    return v
            return default

        # Use exact values from settings/adjust.md
        self.font_size = to_int(get_val(['fontSize', 'subtitle_font_size'], None), 100)
        self.font_name = get_val(['fontName', 'subtitle_font_name'], 'Avenir Black')
        self.max_subtitle_lines = to_int(get_val('max_subtitle_lines', None), 2)

        # DEBUG: Log what font was loaded
        import logging
        logger = logging.getLogger(__name__)
        logger.info(f"DEBUG: CanvasKaraokeRenderer initialized with font_name={self.font_name}, fontSize={self.font_size}")
        
        # Colors
        self.text_color = self._hex_to_rgb(get_val(['textColor', 'textColor'], '#ffff00'))
        self.primary_color = self._hex_to_rgb(get_val(['primaryColor', 'subtitle_primary_color'], '#ffffff'))
        self.past_color = self._hex_to_rgb(get_val(['pastColor', 'pastColor'], '#cccccc'))
        self.outline_color = self._hex_to_rgb(get_val(['outlineColor', 'outlineColor'], '#000000'))
        
        # Glow
        self.glow_color = self._hex_to_rgb(get_val(['glowColor', 'textColor'], '#ffff00'))
        self.glow_blur = to_int(get_val(['glowBlur', 'glowBlur'], None), 0)

        # Background
        self.bg_color = self._hex_to_rgb(get_val(['bgColor', 'subtitle_bg_color'], '#000000'))
        self.bg_opacity = to_float(get_val(['bgOpacity', 'subtitle_bg_opacity'], None), 0.70)
        if self.bg_opacity > 1.0: self.bg_opacity /= 100.0
        
        # Force Normal/Karaoke mode if any highlight effect is chosen
        self.mode = settings.get('mode', 'standard')
        if self.mode == 'standard' and self.effects.effect_type != 'none':
            self.mode = 'normal'
        
        self.font_weight = settings.get('font_weight')
        if not self.font_weight:
            self.font_weight = 'bold' if settings.get('subtitle_bold') else 'normal'

        # Subtitle positioning
        self.subtitle_position = get_val('subtitle_position', 'bottom')
        self.subtitle_left = to_int(get_val('subtitle_left', None), 540)
        self.subtitle_top = to_int(get_val('subtitle_top', None), 1600)
        self.subtitle_h_align = get_val(['subtitle_h_align', 'horizontal_align'], 'center')
        self.subtitle_v_align = get_val(['subtitle_v_align', 'vertical_align'], 'bottom')
        self.subtitle_offset = to_float(get_val('offset', 0), 0)
        
        self._subtitle_word_cache = {}
        self._overlay_layer = None
        self._font_path_cache = {}
        self._font_obj_cache = {}

        # Title settings
        self.show_title = settings.get('show_title') is True
        self.title_text = get_val('title', '')
        self.title_top = to_int(get_val('title_top', None), 150)
        self.title_text_color = self._hex_to_rgb(get_val('title_text_color', '#00ff9d'))
        self.title_font_weight = str(get_val('title_font_weight', '800'))
        self.title_bg_type = get_val('title_bg_type', 'gradient')
        self.title_all_caps = settings.get('title_all_caps') is not False
        self.title_outline_width = to_float(get_val('title_outline_width', None), 0)
        self.title_outline_color = self._hex_to_rgb(get_val('title_outline_color', '#000000'))
        self.title_font_size_pref = to_int(get_val('title_font_size', None), 67) # Exact match to adjust.md

        # Words
        self.words_by_time = sorted(self.word_timestamps, key=lambda w: w['start'])
        self.is_rtl = self._is_arabic(self.word_timestamps)
        self._title_pre_rendered = False
        
        # New: Animation settings for exact match
        self.animations = settings.get('animations', {})
        self.active_effects = settings.get('effects', {})

    def _draw_neon_border(self, draw: ImageDraw.Draw, glow_draw: ImageDraw.Draw, t: float):
        # Exact match for CSS: NO static border, only moving traces.
        color = (0, 255, 157) # #00ff9d
        w, h = 1080, 1920
        
        # Moving Traces (TWO opposite segments)
        period = 4.0
        t_cycle = t % period
        total_len = 2 * (w + h)
        trace_len = total_len * 0.25 # 25% length
        
        # Draw two segments opposite to each other
        for start_offset_pct in [0.0, 0.5]:
            pos = (((t_cycle / period) + start_offset_pct) % 1.0) * total_len
            
            def get_pt(dist):
                dist = dist % total_len
                if dist < w: return (dist, 0)
                if dist < w + h: return (w, dist - w)
                if dist < 2*w + h: return (w - (dist - (w+h)), h)
                return (0, h - (dist - (2*w + h)))

            # High density points for smooth corners
            pts = [get_pt(d) for d in np.linspace(pos, pos + trace_len, 40)]
            
            # Layered trace for massive bloom (Twice as big)
            glow_draw.line(pts, fill=color + (120,), width=200, joint="curve")
            glow_draw.line(pts, fill=color + (200,), width=100, joint="curve")
            # Bright white core (Twice as big)
            draw.line(pts, fill=(255, 255, 255, 255), width=30, joint="curve")

    def _draw_pulse_rings(self, draw: ImageDraw.Draw, glow_draw: ImageDraw.Draw, t: float):
        # Exact match for SVG: 2s cycle, 3 rings, massive expansion
        color = (0, 204, 255) # #00ccff
        cx, cy = 540, 960
        
        for delay in [0, 0.66, 1.33]:
            t_pulse = ((t + delay) % 2.0) / 2.0
            # Scale 0.5 to 4.0 (Huge expansion)
            scale = 0.5 + 3.5 * t_pulse
            # Opacity 0.9 to 0
            alpha = int(255 * 0.9 * (1.0 - t_pulse))
            # Thickness 20 to 2
            width = int(20 * (1.0 - t_pulse) + 2)
            
            radius = 150 * scale
            if alpha > 10:
                # Extra thick glow for rings
                glow_draw.ellipse([cx-radius, cy-radius, cx+radius, cy+radius], outline=color + (int(alpha*0.6),), width=width*4)
                draw.ellipse([cx-radius, cy-radius, cx+radius, cy+radius], outline=color + (alpha,), width=width)

    def _draw_vector_grid(self, draw: ImageDraw.Draw, glow_draw: ImageDraw.Draw, t: float):
        color = (0, 255, 157)
        spacing = 120 # Doubled size (was 60)
        # Smooth float offset for drift (40px over 20s)
        offset = (t * 40.0) / 20.0 
        
        start_offset = (offset % spacing) - spacing
        
        # Draw vertical lines with float precision for smooth motion
        x = start_offset
        while x < 1080 + spacing:
            glow_draw.line([(x, 0), (x, 1920)], fill=color + (40,), width=6)
            draw.line([(x, 0), (x, 1920)], fill=color + (80,), width=3)
            x += spacing
            
        # Draw horizontal lines with float precision
        y = start_offset
        while y < 1920 + spacing:
            glow_draw.line([(0, y), (1080, y)], fill=color + (30,), width=6)
            draw.line([(0, y), (1080, y)], fill=color + (60,), width=3)
            y += spacing

    def _draw_particles(self, draw: ImageDraw.Draw, t: float):
        # radial gradient dots drift
        spacing = 80
        off_x = (t * 25) % spacing
        off_y = (t * 50) % spacing
        for x in range(int(-off_x), 1080 + spacing, spacing):
            for y in range(int(-off_y), 1920 + spacing, spacing):
                draw.ellipse([x-2, y-2, x+2, y+2], fill=(255, 255, 255, 40))

    def _is_arabic(self, word_timestamps: List[Dict]) -> bool:
        if not word_timestamps: return False
        sample = word_timestamps[:20]
        arabic_chars = 0
        total_chars = 0
        for w in sample:
            txt = w.get('word', '')
            total_chars += len(txt)
            for char in txt:
                if '\u0600' <= char <= '\u06FF' or '\u0750' <= char <= '\u077F':
                    arabic_chars += 1
        return (arabic_chars > total_chars * 0.3) if total_chars > 0 else False

    def _hex_to_rgb(self, hex_color: str) -> Tuple[int, int, int]:
        if not hex_color or not str(hex_color).startswith('#'): return (255, 255, 255)
        try:
            hex_color = str(hex_color).lstrip('#')
            if len(hex_color) == 3: hex_color = ''.join([c*2 for c in hex_color])
            return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
        except: return (255, 255, 255)

    def _get_font(self, size: int, font_name: str = None) -> ImageFont.FreeTypeFont:
        if font_name is None: font_name = self.font_name
        if self.is_rtl and 'Arial' in font_name: font_name = 'DejaVu Sans'

        family = font_name.split(':')[0]
        cache_key = (family, size)
        if cache_key in self._font_obj_cache: return self._font_obj_cache[cache_key]

        font_path = self._font_path_cache.get(family)
        if not font_path:
            # Use absolute path for media/fonts
            import os
            base_dir = Path(__file__).parent.absolute()
            media_fonts_dir = base_dir / 'media' / 'fonts'
            logger.info(f"[FONT DEBUG] Looking for font '{family}', media_fonts_dir={media_fonts_dir}, exists={media_fonts_dir.exists()}")

            if media_fonts_dir.exists():
                # Try exact match
                exact_path = media_fonts_dir / f"{family}.ttf"
                if exact_path.exists():
                    font_path = str(exact_path)
                    logger.info(f"[FONT DEBUG] Found exact match: {font_path}")
                else:
                    # Try common variations for Avenir Black
                    variations = [f"{family}.ttf", f"{family.replace(' ', '')}.ttf", f"{family.replace(' ', '_')}.ttf"]
                    for var in variations:
                        v_path = media_fonts_dir / var
                        if v_path.exists():
                            font_path = str(v_path)
                            logger.info(f"[FONT DEBUG] Found via variation: {font_path}")
                            break
                    
                    if not font_path:
                        # Try case-insensitive match
                        try:
                            for f in os.listdir(str(media_fonts_dir)):
                                target = f"{family.lower()}.ttf".replace('_', ' ').replace('-', ' ')
                                current = f.lower().replace('_', ' ').replace('-', ' ')
                                if current == target:
                                    font_path = str(media_fonts_dir / f)
                                    logger.info(f"[FONT DEBUG] Found via fuzzy match: {font_path}")
                                    break
                        except: pass

            # If not found in media/fonts, try fc-match for system fonts
            if not font_path:
                try:
                    res = subprocess.run(['fc-match', '-f', '%{file}', family], capture_output=True, text=True)
                    if res.returncode == 0 and res.stdout.strip():
                        font_path = res.stdout.strip()
                        logger.info(f"[FONT DEBUG] fc-match returned: {font_path}")
                except: pass

            # Fallback to system fonts
            if not font_path or not os.path.exists(font_path):
                fallbacks = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]
                for p in fallbacks:
                    if os.path.exists(p):
                        font_path = p
                        logger.info(f"[FONT DEBUG] Using fallback: {font_path}")
                        break

            if font_path: self._font_path_cache[family] = font_path

        logger.info(f"[FONT DEBUG] Final font path for '{family}': {font_path}")
        try:
            if font_path: font_obj = ImageFont.truetype(font_path, size)
            else: font_obj = ImageFont.load_default()
        except Exception as e:
            logger.error(f"Error loading font {font_path}: {e}")
            font_obj = ImageFont.load_default()

        self._font_obj_cache[cache_key] = font_obj
        return font_obj

    def _get_word_font(self, word_info: Dict) -> ImageFont.FreeTypeFont:
        # Scale font by pixel-to-point correction (0.75x) to match browser visual size perfectly.
        render_size = int(self.font_size * word_info.get('sizeMultiplier', 1.0) * self.pixel_to_pt)
        return self._get_font(render_size, self.font_name)

    def _get_lines(self, colored_words: List[Dict], max_w: int = 940) -> List[List[Dict]]:
        """Splits colored words into lines based on width."""
        lines = [[]]
        cur_w = 0
        
        # We need a dummy draw object for measurements
        dummy_img = Image.new("RGBA", (1, 1))
        draw = ImageDraw.Draw(dummy_img)

        for i, w_info in enumerate(colored_words):
            f = self._get_word_font(w_info)
            bbox = draw.textbbox((0, 0), w_info['text'], font=f)
            w_w = bbox[2] - bbox[0]
            s_w = draw.textbbox((0, 0), " ", font=f)[2] - draw.textbbox((0, 0), " ", font=f)[0]
            
            if not lines[-1] or cur_w + s_w + w_w <= max_w:
                lines[-1].append({**w_info, 'font': f, 'width': w_w, 'space': s_w})
                cur_w += (s_w + w_w)
            else:
                lines.append([{**w_info, 'font': f, 'width': w_w, 'space': s_w}])
                cur_w = w_w
        return lines

    def split_segments_by_max_lines(self, segments: List[Dict], word_timestamps: List[Dict]) -> List[Dict]:
        """Ensures each segment results in no more than self.max_subtitle_lines."""
        if not segments: return []
        
        final_segments = []
        for seg in segments:
            # Get words for this segment
            seg_text = seg.get('text', '')
            words = seg_text.split()
            if not words:
                final_segments.append(seg)
                continue
            
            # Map words to timestamps if available
            seg_words_ts = []
            s_abs = seg['start'] if isinstance(seg['start'], (int, float)) else parse_srt_time(seg['start'])
            e_abs = seg['end'] if isinstance(seg['end'], (int, float)) else parse_srt_time(seg['end'])
            
            for w in word_timestamps:
                if w['start'] < e_abs - 0.02 and w['end'] > s_abs + 0.02:
                    seg_words_ts.append(w)
            
            # Create word info for measurement
            colored_words = [{'text': w, 'sizeMultiplier': 1.0} for w in words]
            lines = self._get_lines(colored_words)
            
            if len(lines) <= self.max_subtitle_lines:
                final_segments.append(seg)
                continue
            
            # Need to split. Let's group lines into chunks of max_subtitle_lines
            for chunk_idx, i in enumerate(range(0, len(lines), self.max_subtitle_lines)):
                chunk = lines[i : i + self.max_subtitle_lines]
                chunk_words = []
                for line in chunk:
                    for w in line:
                        chunk_words.append(w['text'])
                
                first_word_idx = sum(len(l) for l in lines[:i])
                last_word_idx = first_word_idx + sum(len(l) for l in chunk) - 1
                
                s_t = s_abs
                e_t = e_abs
                
                if seg_words_ts:
                    if first_word_idx < len(seg_words_ts):
                        s_t = seg_words_ts[first_word_idx]['start']
                    elif first_word_idx > 0:
                        s_t = seg_words_ts[-1]['end']
                        
                    if last_word_idx < len(seg_words_ts):
                        e_t = seg_words_ts[last_word_idx]['end']
                    
                    if i + self.max_subtitle_lines < len(lines):
                        next_first_idx = last_word_idx + 1
                        if next_first_idx < len(seg_words_ts):
                            e_t = seg_words_ts[next_first_idx]['start']
                else:
                    total_words = len(words)
                    duration = e_abs - s_abs
                    s_t = s_abs + (first_word_idx / total_words) * duration
                    e_t = s_abs + ((last_word_idx + 1) / total_words) * duration
                
                # Format for UI/SRT
                def format_time(secs):
                    h = int(secs // 3600)
                    m = int((secs % 3600) // 60)
                    s = secs % 60
                    return f"{h:02d}:{m:02d}:{s:06.3f}".replace('.', ',')

                new_seg = {
                    'start': format_time(s_t) if isinstance(seg['start'], str) else s_t,
                    'end': format_time(e_t) if isinstance(seg['end'], str) else e_t,
                    'text': ' '.join(chunk_words)
                }
                
                # Preserve and adjust sequence number for UI
                if 'sequence' in seg:
                    new_seg['sequence'] = f"{seg['sequence']}.{chunk_idx+1}"
                
                final_segments.append(new_seg)
                
        return final_segments

    def get_words_at_time_for_subtitle(self, current_time: float, subtitle_data: str, subtitle_start: float, subtitle_end: float) -> Tuple[List[Dict], int, List[Dict]]:
        words = subtitle_data.split()
        cache_key = f"{subtitle_start}_{subtitle_end}_{subtitle_data[:50]}"
        if cache_key in self._subtitle_word_cache:
            sub_word_ts = self._subtitle_word_cache[cache_key]
        else:
            sub_word_ts = []
            for w in self.words_by_time:
                if w['start'] < subtitle_end - 0.05 and w['end'] > subtitle_start + 0.05:
                    sub_word_ts.append(w)
            self._subtitle_word_cache[cache_key] = sub_word_ts

        highlighted_index = -1
        for i, ts in enumerate(sub_word_ts):
            if ts['start'] <= current_time < ts['end']:
                highlighted_index = i
                break

        colored_words = []
        for j, word_txt in enumerate(words):
            word_color = self.primary_color
            if self.mode != 'standard' and j < len(sub_word_ts):
                ts = sub_word_ts[j]
                if current_time >= ts['end']:
                    word_color = self.past_color if self.mode == 'cumulative' else self.primary_color
                elif current_time >= ts['start']:
                    word_color = self.text_color
            
            colored_words.append({'text': word_txt, 'color': word_color, 'sizeMultiplier': 1.0})
        return colored_words, highlighted_index, sub_word_ts

    def render_frame(self, frame: np.ndarray, current_time: float, subtitle_text: str, subtitle_start: float = None, subtitle_end: float = None, subtitle_seq: int = None, animation_time: float = None, cue_settings: Dict = None) -> np.ndarray:
        if animation_time is None: animation_time = current_time
        
        # Determine positioning for this frame
        current_pos = self.subtitle_position
        current_top = self.subtitle_top
        current_left = self.subtitle_left
        current_h_align = self.subtitle_h_align
        current_v_align = self.subtitle_v_align

        if cue_settings:
            if 'position' in cue_settings and cue_settings['position']:
                current_pos = cue_settings['position']
            if 'horizontalAlign' in cue_settings and cue_settings['horizontalAlign']:
                current_h_align = cue_settings['horizontalAlign']
            if 'verticalAlign' in cue_settings and cue_settings['verticalAlign']:
                current_v_align = cue_settings['verticalAlign']
            if 'customPosition' in cue_settings and cue_settings['customPosition']:
                current_top = cue_settings['customPosition'].get('top', current_top)
                current_left = cue_settings['customPosition'].get('centerX', cue_settings['customPosition'].get('left', current_left))

        # SANITY CHECK: If coordinates are out of bounds (due to bug), 
        # reset them to center to keep subtitle visible
        if current_top > 2000 or current_top < -100: current_top = 960
        if current_left > 1200 or current_left < -100: current_left = 540
        
        if self.show_title and not self._title_pre_rendered:
            self._precalculate_title_properties()
            self._title_pre_rendered = True

        if frame.shape[1] != 1080 or frame.shape[0] != 1920:
            frame_resized = cv2.resize(frame, (1080, 1920))
        else:
            frame_resized = frame

        pil_image = Image.fromarray(cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB))
        overlay = Image.new("RGBA", pil_image.size, (0, 0, 0, 0))
        glow_overlay = Image.new("RGBA", pil_image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        glow_draw = ImageDraw.Draw(glow_overlay)
        
        # --- RENDER VECTOR ANIMATIONS (EXACT CANVAS MATCH) ---
        # 1. Global Animations
        if self.animations.get('vectorGrid'): self._draw_vector_grid(draw, glow_draw, animation_time)
        if self.animations.get('particles'): self._draw_particles(draw, animation_time)
        if self.animations.get('pulse'): self._draw_pulse_rings(draw, glow_draw, animation_time)
        if self.animations.get('neonBorder'): self._draw_neon_border(draw, glow_draw, animation_time)
        
        # 2. Marker-based Animations
        markers = self.settings.get('effect_markers', [])
        for m in markers:
            s, e = m.get('start_time', 0), m.get('end_time', 0)
            if s <= animation_time <= e:
                etype = m.get('type')
                if etype == 'pulse': self._draw_pulse_rings(draw, glow_draw, animation_time)
                elif etype == 'neonBorder': self._draw_neon_border(draw, glow_draw, animation_time)
                elif etype == 'vectorGrid': self._draw_vector_grid(draw, glow_draw, animation_time)

        # Apply high-quality blur to glow layer for bloom effect
        if self.animations.get('neonBorder') or self.animations.get('pulse') or self.animations.get('vectorGrid'):
            glow_overlay = glow_overlay.filter(ImageFilter.GaussianBlur(radius=25))

        if self.show_title and hasattr(self, 'title_surface'):
            overlay.paste(self.title_surface, (0, 0), self.title_surface)
        
        # Merge glow and main overlay
        combined_overlay = Image.alpha_composite(glow_overlay, overlay)

        if subtitle_text and subtitle_text.strip():
            # Render subtitles on a separate layer to keep them sharp (no blur)
            sub_overlay = Image.new("RGBA", pil_image.size, (0, 0, 0, 0))
            sub_draw = ImageDraw.Draw(sub_overlay)
            
            colored_words, highlight_idx, sub_ts = self.get_words_at_time_for_subtitle(current_time, subtitle_text, subtitle_start, subtitle_end)
            lines = self._get_lines(colored_words)
            if len(lines) > self.max_subtitle_lines: lines = lines[:self.max_subtitle_lines]
            
            line_h = self.font_size * self.pixel_to_pt * 1.3
            total_h = len(lines) * line_h
            
            if current_pos == 'top': start_y = 300
            elif current_pos == 'middle': start_y = (1920 - total_h) / 2
            elif current_pos == 'custom': start_y = current_top - (total_h / 2)
            else: 
                if current_v_align == 'top': start_y = 300
                elif current_v_align == 'middle': start_y = (1920 - total_h) / 2
                else: start_y = 1920 - 300 - total_h
            
            bg_alpha = int(self.bg_opacity * 255)
            if bg_alpha > 0:
                y = start_y
                for line in lines:
                    line_w = sum(w['width'] + w['space'] for w in line) - line[-1]['space']
                    x_c = current_left if current_pos == 'custom' else 540
                    x1 = x_c - line_w if current_h_align == 'left' else (x_c if current_h_align == 'right' else x_c - (line_w / 2))
                    sub_draw.rectangle([x1 - 25, y, x1 + line_w + 25, y + line_h], fill=self.bg_color + (bg_alpha,))
                    y += line_h

            y = start_y
            word_counter = 0
            for line in lines:
                line_w = sum(w['width'] + w['space'] for w in line) - line[-1]['space']
                x_c = current_left if current_pos == 'custom' else 540
                cur_x = x_c - line_w if current_h_align == 'left' else (x_c if current_h_align == 'right' else x_c - (line_w / 2))
                if self.is_rtl: cur_x += line_w

                for w in line:
                    is_active = word_counter == highlight_idx
                    eff = self.effects.apply_word_effect(w, current_time, None, None, is_active)
                    w_col = eff['color']
                    if isinstance(w_col, str): w_col = self._hex_to_rgb(w_col)
                    
                    draw_x, draw_y = cur_x + eff['offset_x'], y + (line_h / 2) + eff['offset_y']
                    anchor = "rm" if self.is_rtl else "lm"
                    
                    if eff.get('opacity', 1.0) > 0.1:
                        sub_draw.text((draw_x, draw_y), w['text'], fill=w_col + (255,), font=w['font'], anchor=anchor, stroke_width=3, stroke_fill=self.outline_color + (255,))
                    
                    step = (w['width'] + w['space'])
                    if self.is_rtl: cur_x -= step
                    else: cur_x += step
                    word_counter += 1
                y += line_h
            
            combined_overlay = Image.alpha_composite(combined_overlay, sub_overlay)

        final = Image.alpha_composite(pil_image.convert("RGBA"), combined_overlay)
        return final.convert("RGB").tobytes()

    def _precalculate_title_properties(self):
        if not self.title_text: return
        img = Image.new("RGBA", (1080, 1920), (0,0,0,0))
        d = ImageDraw.Draw(img)
        f = self._get_font(int(self.title_font_size_pref * self.pixel_to_pt), self.font_name)
        txt = self.title_text.upper() if self.title_all_caps else self.title_text
        bbox = d.textbbox((540, self.title_top), txt, font=f, anchor="mm")
        pad = 30
        d.rounded_rectangle([bbox[0]-pad, bbox[1]-pad/2, bbox[2]+pad, bbox[3]+pad/2], radius=15, fill=(0,0,0,180))
        d.text((540, self.title_top), txt, fill=self.title_text_color+(255,), font=f, anchor="mm", stroke_width=3, stroke_fill=self.title_outline_color+(255,))
        self.title_surface = img

    def release(self):
        if self.cap: self.cap.release()

def generate_dynamic_subtitles(word_timestamps: List[Dict], max_words=8, max_pause=0.8) -> List[Dict]:
    """
    Groups individual words into subtitle-like segments based on count and pauses.
    Provides a high-accuracy fallback when SRT files are incorrect.
    """
    if not word_timestamps: return []
    
    segments = []
    current_segment = []
    
    for i, word in enumerate(word_timestamps):
        current_segment.append(word)
        
        # Check if we should break the segment
        should_break = False
        
        # 1. Word count limit
        if len(current_segment) >= max_words:
            should_break = True
            
        # 2. Significant pause detection
        if not should_break and i < len(word_timestamps) - 1:
            pause = word_timestamps[i+1]['start'] - word['end']
            if pause > max_pause:
                should_break = True
                
        # 3. Punctuation break
        if not should_break and word['word'].strip().endswith(('.', '?', '!', ':')):
            should_break = True
            
        if should_break:
            segments.append({
                'start': current_segment[0]['start'],
                'end': current_segment[-1]['end'],
                'text': ' '.join([w['word'].strip() for w in current_segment])
            })
            current_segment = []
            
    # Add final segment
    if current_segment:
        segments.append({
            'start': current_segment[0]['start'],
            'end': current_segment[-1]['end'],
            'text': ' '.join([w['word'].strip() for w in current_segment])
        })
        
    return segments

def render_canvas_karaoke_video(video_path, word_timestamps_path, subtitle_srt_path, output_path, start_time, end_time, settings, progress_callback=None, is_already_trimmed=False, srt_mode='auto'):
    # Initialize timing mode
    is_rel = (srt_mode == 'relative')
    
    # 1. Load high-accuracy word data first
    with open(word_timestamps_path, 'r') as f: all_words = json.load(f).get('words', [])
    
    # CRITICAL: Filter words to ONLY the ones within our theme range (+ buffer)
    # Use a larger 0.5s look-back buffer to ensure we catch the first segment's words
    words = [w for w in all_words if (start_time - 0.5) <= w['start'] <= (end_time + 0.5)]
    
    # 2. Load SRT as the primary source for segment boundaries
    # This preserves capitalization and specific word groupings from the original transcription
    subtitles = _parse_srt(subtitle_srt_path)
    
    # Check if we should use dynamic grouping (only if SRT is missing or empty)
    if not subtitles:
        logger.info("SRT file missing or empty. Falling back to dynamic word grouping.")
        subtitles = generate_dynamic_subtitles(words)
        srt_mode = 'absolute'
        is_rel = False
    else:
        logger.info(f"Using {len(subtitles)} segments from SRT file.")
        
        # --- ROBUST TIMING DETECTION ---
        if srt_mode == 'auto' and subtitles:
            # Check if subtitles match absolute video timestamps
            has_subs_at_theme_time = any(abs(s['start'] - start_time) < 10.0 for s in subtitles)
            if has_subs_at_theme_time: is_rel = False
            else: is_rel = True
            logger.info(f"Auto-detected SRT Mode: {'Relative' if is_rel else 'Absolute'}")

    # 3. Load manual edits
    edits = {}
    srt_p = Path(subtitle_srt_path)
    t_num = settings.get("theme_number", 0)
    edit_file = srt_p.parent / 'shorts' / f'theme_{int(t_num):03d}_edits.json'
    if not edit_file.exists(): edit_file = srt_p.parent / srt_p.name.replace('.srt', '_edits.json')
    if edit_file.exists():
        with open(edit_file, 'r', encoding='utf-8') as f: edits = json.load(f)

    # Initialize renderer and split segments FIRST, before applying edits
    # DEBUG: Log incoming font settings
    logger.info(f"DEBUG: render_canvas_karaoke_video settings: fontName={settings.get('fontName')}, fontSize={settings.get('fontSize')}")
    
    renderer = UniversalSubtitleRenderer(video_path, words, settings)
    
    # ENFORCE MAX LINES: Split segments if they result in too many lines
    subtitles = renderer.split_segments_by_max_lines(subtitles, words)

    # Apply manual edits to the (now split) segments
    if edits:
        logger.info(f"Applying {len(edits)} manual edits to SRT segments...")
        
        # We'll build a final list of segments by matching edits to SRT blocks
        # or replacing SRT blocks with edited ones.
        final_segments = []
        theme_meta_start = settings.get('theme_meta_start', 0)
        
        # Use a set to track which edited keys we've handled
        applied_edit_keys = set()
        
        for sub in subtitles:
            # Check if this SRT segment matches an edit
            # Edits are keyed by "start_end"
            match_found = False
            for edit_key, edited_text in edits.items():
                e_start, e_end = map(parse_srt_time, edit_key.split('_'))
                
                # IMPORTANT: Edits are ALWAYS stored with absolute timestamps in theme_XXX_edits.json.
                # If we are matching against a relative SRT (starting at 0), we need to compare
                # the SRT time (sub['start']) with the relative version of the edit time.
                if is_rel:
                    # sync_base is where the theme starts in the master video
                    sync_base = theme_meta_start if theme_meta_start > 0 else start_time
                    e_start_rel = e_start - sync_base
                    e_end_rel = e_end - sync_base
                    
                    # Match using relative times with robust tolerance
                    is_match = abs(sub['start'] - e_start_rel) < 0.05
                else:
                    # Match using absolute times with robust tolerance
                    is_match = abs(sub['start'] - e_start) < 0.05

                if is_match:
                    final_segments.append({
                        'start': sub['start'],
                        'end': sub['end'],
                        'text': edited_text,
                        'is_edited': True
                    })
                    applied_edit_keys.add(edit_key)
                    match_found = True
                    break
            
            if not match_found:
                final_segments.append(sub)
        
        # Add any edits that didn't match existing SRT segments (new blocks)
        for edit_key, edited_text in edits.items():
            if edit_key not in applied_edit_keys:
                e_start, e_end = map(parse_srt_time, edit_key.split('_'))
                
                # If SRT is relative, we must store relative times for the new segment
                if is_rel:
                    sync_base = theme_meta_start if theme_meta_start > 0 else start_time
                    e_start = e_start - sync_base
                    e_end = e_end - sync_base
                
                final_segments.append({
                    'start': e_start,
                    'end': e_end,
                    'text': edited_text,
                    'is_edited': True
                })
        
        # Re-sort everything by start time
        subtitles = sorted(final_segments, key=lambda s: s['start'])
    
    # CRITICAL: If we are using the master (untrimmed) video, we MUST seek to start_time
    if not is_already_trimmed and start_time > 0:
        logger.info(f"Seeking master video to start_time: {start_time}s")
        renderer.cap.set(cv2.CAP_PROP_POS_MSEC, start_time * 1000.0)

    subtitles_by_start = sorted(subtitles, key=lambda s: s['start'])
    
    # Use a local .tmp directory instead of /tmp (tmpfs) to save RAM
    # NOTE: use a unique directory per render — concurrent renders in the same
    # process (same PID) would otherwise share/clobber out.mp4 and race on rmtree.
    import tempfile
    temp_root = Path(video_path).parent / '.tmp'
    temp_root.mkdir(exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix=f"render_{os.getpid()}_", dir=temp_root))
    tmp_out = temp_dir / "out.mp4"
    
    crf = str(settings.get('export_crf', '22'))
    preset = settings.get('export_preset', 'ultrafast')
    
    ffmpeg_cmd = [
        'ffmpeg', '-nostdin', '-y', '-f', 'rawvideo', '-vcodec', 'rawvideo',
        '-s', '1080x1920', '-pix_fmt', 'rgb24', '-r', '30', '-i', '-',
        '-i', str(Path(video_path).absolute()),
        '-t', str(end_time - start_time), # Limit audio input length
        '-map', '0:v:0', '-map', '1:a:0?', '-c:v', 'libx264', '-preset', preset, '-crf', crf,
        '-pix_fmt', 'yuv420p',
        '-c:a', 'aac', '-b:a', '128k', '-ar', '44100',
        '-t', str(end_time - start_time), # FINAL duration limit for output
        str(tmp_out)
    ]
    
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    total_f = int((end_time - start_time) * 30)
    
    # Determine the reference time for SRT lookup
    # If the SRT is relative, it's relative to theme_meta_start (the original theme bounds)
    srt_ref_start = settings.get('theme_meta_start', start_time)
    subtitle_offset = to_float(settings.get('offset', 0), 0)
    
    for f_idx in range(total_f):
        ret, frame = renderer.cap.read()
        if not ret: break
        
        rel_t = f_idx / 30.0
        # Determine lookup time for finding the CORRECT subtitle segment.
        # In the UI, currentCue is found using currentTime.
        # But adjustedTime = currentTime - offsetSeconds is used for word highlighting.
        
        if is_rel:
            # If the video is already trimmed (Pass 2), the current video frame rel_t
            # corresponds directly to the timestamps in the relative SRT.
            if is_already_trimmed:
                lookup_t = rel_t
            else:
                # If we are rendering against the full video (Pass 1 or absolute mode),
                # we anchor the relative SRT to srt_ref_start.
                lookup_t = (start_time + rel_t) - srt_ref_start
        else:
            # Absolute SRTs match the original video timestamps.
            lookup_t = start_time + rel_t
            
        # Apply offset to the time used for word lookup
        # In the UI, adjustedTime = currentTime - offsetSeconds
        adjusted_abs_t = (start_time + rel_t) - subtitle_offset
        
        # Ensure we don't look for negative times
        lookup_t = max(0.0, lookup_t) 
        
        # Best Match Search with a small look-back buffer (0.5s)
        matched = None
        for s in subtitles_by_start:
            if (s['start'] - 0.05) <= lookup_t <= (s['end'] + 0.05):
                matched = s
                break
            elif s['start'] > lookup_t + 0.1: break
        
        txt, s_s, s_e = "", 0, 0
        if matched:
            txt = matched['text']
            # Map segment times back to absolute for the renderer to match absolute word JSON
            if is_rel:
                # srt_ref_start is the absolute time where theme 00:00:00 is.
                base = srt_ref_start if not is_already_trimmed else start_time
                s_s = matched['start'] + base
                s_e = matched['end'] + base
            else:
                s_s = matched['start']
                s_e = matched['end']

        # Get per-cue formatting if available
        formatting = settings.get('formatting', {})
        cue_settings = None
        
        if matched:
            seq_key = str(matched.get('sequence', ''))
            cue_settings = formatting.get(seq_key)
            
            # ROBUST FALLBACK: If sequence match fails, try to find by timestamp or text
            if not cue_settings:
                # Try matching by timestamp (start time) - allow small floating point drift
                for k, v in formatting.items():
                    if isinstance(v, dict) and 'timestamp' in v:
                        try:
                            # Convert JSON timestamp to seconds for comparison
                            # Handle both "00:00:00.000" and "00:00:00,000"
                            k_ts = parse_srt_time(v['timestamp'].replace(',', '.'))
                            if abs(k_ts - s_s) < 0.1: # 100ms tolerance
                                cue_settings = v
                                break
                        except: continue
                
                # Try matching by text if still not found
                if not cue_settings:
                    clean_txt = txt.strip().lower()
                    for k, v in formatting.items():
                        if isinstance(v, dict) and v.get('_text', '').strip().lower() == clean_txt:
                            cue_settings = v
                            break

        # CRITICAL: render_frame and get_words_at_time_for_subtitle use current_time 
        # to find the highlight word. Since words_by_time is ALWAYS absolute,
        # we MUST pass adjusted_abs_t (which has the user offset applied).
        # We pass the raw absolute time (start_time + rel_t) as animation_time.
        raw = renderer.render_frame(frame, adjusted_abs_t, txt, s_s, s_e, animation_time=(start_time + rel_t), cue_settings=cue_settings)
        try: proc.stdin.write(raw)
        except: break
        
        if progress_callback and f_idx % 30 == 0:
            progress_callback((f_idx / total_f) * 100, "rendering", f"Frame {f_idx}/{total_f}")

    proc.stdin.close()
    stdout, stderr = proc.communicate()
    if proc.returncode != 0:
        err_msg = stderr.decode('utf-8', errors='replace') if stderr else "No error message"
        logger.error(f"FFmpeg rendering failed: {err_msg}")
        raise Exception(f"Subtitle rendering failed: {err_msg}")
    
    out_p = Path(output_path).absolute()
    if os.path.exists(out_p): os.remove(out_p)
    import shutil
    shutil.move(str(tmp_out), str(out_p))
    shutil.rmtree(temp_dir)
    return True

def _parse_srt(path):
    import re
    if not os.path.exists(path): return []
    # Use utf-8-sig to automatically handle BOM if present, then strip it explicitly to be sure
    try:
        with open(path, 'r', encoding='utf-8-sig', errors='ignore') as f: content = f.read()
    except:
        with open(path, 'r', encoding='utf-8', errors='ignore') as f: content = f.read()
    
    # Strip BOM and normalize line endings
    content = content.lstrip('\ufeff').replace('\r\n', '\n').strip()
    
    # Split by double newline to get potential SRT blocks
    blocks = re.split(r'\n\s*\n', content)
    subs = []
    
    for block in blocks:
        lines = block.strip().split('\n')
        if not lines: continue

        # Look for the timing line (e.g., 00:00:01,000 --> 00:00:02,000)
        for i, line in enumerate(lines):
            time_match = re.search(r'(\d{2}:\d{2}:\d{2}[.,]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[.,]\d{3})', line)
            if time_match:
                # Sequence number is usually the line before the timing line
                sequence = lines[i-1].strip() if i > 0 else str(len(subs) + 1)

                def p(t):
                    h, m, s = map(float, t.replace(',', '.').split(':'))
                    return h * 3600 + m * 60 + s

                start = p(time_match.group(1))
                end = p(time_match.group(2))

                # Everything after the timing line is the subtitle text
                text = '\n'.join(lines[i+1:]).strip()

                subs.append({
                    'sequence': sequence,
                    'start': start,
                    'end': end,
                    'text': text
                })
                break # Move to next block
    return subs

def parse_srt_time(ts):
    if not ts: return 0.0
    h, m, s = ts.replace(',', '.').split(':')
    return int(h) * 3600 + int(m) * 60 + float(s)
