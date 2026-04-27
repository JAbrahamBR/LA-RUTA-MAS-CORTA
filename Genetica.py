"""
Algoritmo Genético Visual tipo Juego — Optimización de Rutas (TSP)
Autor: Proyecto académico
Descripción:
    Visualización interactiva de un algoritmo genético para resolver un problema
    de optimización de rutas. El sistema muestra ciudades en un mapa, rutas que
    evolucionan generación por generación y un agente que recorre la mejor ruta.

Requisitos:
    pip install pygame

Ejecución:
    python Genetica_TSP_Juego_lento_visual.py
"""

import math
import random
import time
from dataclasses import dataclass
from typing import List, Tuple

try:
    import pygame
except ImportError:
    raise SystemExit(
        "Falta instalar pygame. Ejecuta en PowerShell:\n\n"
        "pip install pygame\n\n"
        "Luego ejecuta de nuevo:\n"
        "python Genetica_TSP_Juego_lento_visual.py"
    )

# ==============================
# CONFIGURACIÓN GENERAL
# ==============================
WIDTH, HEIGHT = 1180, 720
MAP_W = 820
PANEL_X = MAP_W
FPS = 60

NUM_CIUDADES = 12
POBLACION_SIZE = 120
# En modo visual conviene avanzar lento para que el usuario vea la evolución.
GENERACIONES_POR_TICK = 1
PROB_MUTACION = 0.06
PROB_CRUCE = 0.84
ELITISMO = 4
TORNEO_K = 3

# Pausa automática por convergencia: si la mejor ruta no mejora
# durante varias generaciones, el juego se detiene solo.
LIMITE_SIN_MEJORA = 120
MEJORA_MINIMA = 0.001

MARGEN = 70
AGENT_SPEED = 2.8

# Paleta visual
FONDO = (13, 18, 32)
PANEL = (21, 29, 48)
PANEL_2 = (30, 41, 65)
TEXTO = (235, 241, 255)
TEXTO_SUAVE = (160, 174, 200)
AZUL = (90, 170, 255)
VERDE = (90, 220, 155)
AMARILLO = (255, 210, 90)
ROJO = (245, 95, 95)
MORADO = (170, 120, 255)
LINEA_INICIAL = (95, 105, 130)
LINEA_MEJOR = (45, 210, 150)
LINEA_ACTUAL = (80, 150, 255)
CIUDAD = (245, 245, 250)
CIUDAD_BORDE = (60, 160, 255)
BOTON = (45, 60, 90)
BOTON_HOVER = (65, 85, 125)
BOTON_ACTIVO = (52, 120, 90)

random.seed()


@dataclass
class Ciudad:
    nombre: str
    x: int
    y: int


class Button:
    def __init__(self, rect: pygame.Rect, text: str, font, callback, color=BOTON):
        self.rect = rect
        self.text = text
        self.font = font
        self.callback = callback
        self.color = color

    def draw(self, screen):
        mouse = pygame.mouse.get_pos()
        hovering = self.rect.collidepoint(mouse)
        color = BOTON_HOVER if hovering else self.color
        pygame.draw.rect(screen, color, self.rect, border_radius=14)
        pygame.draw.rect(screen, (95, 115, 150), self.rect, 1, border_radius=14)
        label = self.font.render(self.text, True, TEXTO)
        screen.blit(label, label.get_rect(center=self.rect.center))

    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                self.callback()


# ==============================
# FUNCIONES DEL PROBLEMA TSP
# ==============================

def crear_ciudades(n: int) -> List[Ciudad]:
    nombres = [chr(ord('A') + i) for i in range(n)]
    ciudades = []
    usados = []
    for nombre in nombres:
        intentos = 0
        while True:
            intentos += 1
            x = random.randint(MARGEN, MAP_W - MARGEN)
            y = random.randint(MARGEN, HEIGHT - MARGEN)
            if all(math.dist((x, y), p) > 80 for p in usados) or intentos > 200:
                usados.append((x, y))
                ciudades.append(Ciudad(nombre, x, y))
                break
    return ciudades


def distancia(ciudades: List[Ciudad], ruta: List[int]) -> float:
    total = 0.0
    for i in range(len(ruta)):
        a = ciudades[ruta[i]]
        b = ciudades[ruta[(i + 1) % len(ruta)]]
        total += math.hypot(a.x - b.x, a.y - b.y)
    return total


def crear_individuo(n: int) -> List[int]:
    ruta = list(range(n))
    random.shuffle(ruta)
    return ruta


def crear_poblacion(tam: int, n_ciudades: int) -> List[List[int]]:
    return [crear_individuo(n_ciudades) for _ in range(tam)]


def torneo(poblacion, ciudades) -> List[int]:
    candidatos = random.sample(poblacion, TORNEO_K)
    candidatos.sort(key=lambda r: distancia(ciudades, r))
    return candidatos[0][:]


def cruce_ordenado(p1: List[int], p2: List[int]) -> List[int]:
    if random.random() > PROB_CRUCE:
        return p1[:]

    n = len(p1)
    a, b = sorted(random.sample(range(n), 2))
    hijo = [-1] * n
    hijo[a:b + 1] = p1[a:b + 1]

    pos = (b + 1) % n
    for gen in p2:
        if gen not in hijo:
            hijo[pos] = gen
            pos = (pos + 1) % n
    return hijo


def mutar(ruta: List[int]) -> List[int]:
    ruta = ruta[:]
    if random.random() < PROB_MUTACION:
        i, j = random.sample(range(len(ruta)), 2)
        ruta[i], ruta[j] = ruta[j], ruta[i]
    return ruta


def evolucionar(poblacion, ciudades):
    poblacion.sort(key=lambda r: distancia(ciudades, r))
    nueva = [r[:] for r in poblacion[:ELITISMO]]

    while len(nueva) < len(poblacion):
        p1 = torneo(poblacion, ciudades)
        p2 = torneo(poblacion, ciudades)
        hijo = cruce_ordenado(p1, p2)
        hijo = mutar(hijo)
        nueva.append(hijo)

    nueva.sort(key=lambda r: distancia(ciudades, r))
    return nueva


def texto_ruta(ciudades, ruta):
    nombres = [ciudades[i].nombre for i in ruta]
    nombres.append(ciudades[ruta[0]].nombre)
    return " → ".join(nombres)


# ==============================
# APP VISUAL
# ==============================
class GeneticGame:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Algoritmo Genético — Optimización de Rutas tipo Juego")
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()

        self.font_xl = pygame.font.SysFont("Segoe UI", 30, bold=True)
        self.font_lg = pygame.font.SysFont("Segoe UI", 21, bold=True)
        self.font_md = pygame.font.SysFont("Segoe UI", 17)
        self.font_sm = pygame.font.SysFont("Segoe UI", 14)
        self.font_mono = pygame.font.SysFont("Consolas", 14)

        self.running = True
        self.paused = True
        self.finished = False
        self.max_generaciones = 600
        self.speed_factor = 1
        self.last_generation_ms = 0
        self.delay_by_speed = {1: 320, 2: 180, 4: 90, 8: 45}
        self.show_initial = True

        self.buttons = []
        self.reset_world()
        self.create_buttons()

    def reset_world(self):
        self.ciudades = crear_ciudades(NUM_CIUDADES)
        self.poblacion = crear_poblacion(POBLACION_SIZE, len(self.ciudades))
        self.poblacion.sort(key=lambda r: distancia(self.ciudades, r))

        self.generacion = 0
        self.best_route = self.poblacion[0][:]
        self.current_route = self.poblacion[-1][:]
        self.initial_route = self.best_route[:]
        self.initial_distance = distancia(self.ciudades, self.initial_route)
        self.best_distance = self.initial_distance
        self.prev_best_distance = self.best_distance
        self.generaciones_sin_mejora = 0
        self.convergencia_detectada = False
        self.finish_reason = ""
        self.avg_distance = sum(distancia(self.ciudades, r) for r in self.poblacion) / len(self.poblacion)
        self.history_best = [self.best_distance]
        self.history_avg = [self.avg_distance]
        self.improvement_flash = 0
        self.finished = False
        self.paused = True
        self.agent_t = 0.0
        self.agent_segment = 0
        self.status_msg = "Presiona INICIAR para comenzar la evolución paso a paso."
        self.last_generation_ms = pygame.time.get_ticks()

    def create_buttons(self):
        x = PANEL_X + 24
        y = 620
        w = 145
        h = 42
        gap = 12
        self.buttons = [
            Button(pygame.Rect(x, y, w, h), "INICIAR", self.font_md, self.toggle_start, BOTON_ACTIVO),
            Button(pygame.Rect(x + w + gap, y, w, h), "NUEVO MAPA", self.font_md, self.new_map),
            Button(pygame.Rect(x, y + h + 10, w, h), "REINICIAR", self.font_md, self.restart),
            Button(pygame.Rect(x + w + gap, y + h + 10, w, h), "VELOCIDAD", self.font_md, self.change_speed),
        ]

    def toggle_start(self):
        if self.finished:
            self.restart()
        self.paused = not self.paused
        self.buttons[0].text = "PAUSAR" if not self.paused else "INICIAR"
        self.status_msg = "Evolucionando rutas..." if not self.paused else "Algoritmo pausado."

    def new_map(self):
        self.reset_world()
        self.buttons[0].text = "INICIAR"
        self.status_msg = "Nuevo mapa generado. Presiona INICIAR."

    def restart(self):
        ciudades_actuales = self.ciudades
        self.ciudades = ciudades_actuales
        self.poblacion = crear_poblacion(POBLACION_SIZE, len(self.ciudades))
        self.poblacion.sort(key=lambda r: distancia(self.ciudades, r))
        self.generacion = 0
        self.best_route = self.poblacion[0][:]
        self.current_route = self.poblacion[-1][:]
        self.initial_route = self.best_route[:]
        self.initial_distance = distancia(self.ciudades, self.initial_route)
        self.best_distance = self.initial_distance
        self.prev_best_distance = self.best_distance
        self.generaciones_sin_mejora = 0
        self.convergencia_detectada = False
        self.finish_reason = ""
        self.avg_distance = sum(distancia(self.ciudades, r) for r in self.poblacion) / len(self.poblacion)
        self.history_best = [self.best_distance]
        self.history_avg = [self.avg_distance]
        self.finished = False
        self.paused = True
        self.agent_t = 0.0
        self.agent_segment = 0
        self.buttons[0].text = "INICIAR"
        self.status_msg = "Reiniciado con el mismo mapa. Presiona INICIAR."
        self.last_generation_ms = pygame.time.get_ticks()

    def change_speed(self):
        self.speed_factor = {1: 2, 2: 4, 4: 8, 8: 1}[self.speed_factor]
        self.status_msg = f"Velocidad del algoritmo: x{self.speed_factor}"

    def update_algorithm(self):
        if self.paused or self.finished:
            return

        # Control de tiempo: evita que el algoritmo llegue al resultado en segundos.
        # Así se observa cómo la ruta va cambiando de forma progresiva.
        ahora = pygame.time.get_ticks()
        delay = self.delay_by_speed.get(self.speed_factor, 180)
        if ahora - self.last_generation_ms < delay:
            return
        self.last_generation_ms = ahora

        if self.generacion >= self.max_generaciones:
            self.finished = True
            self.paused = True
            self.buttons[0].text = "INICIAR"
            self.finish_reason = "Límite de generaciones alcanzado"
            self.status_msg = "Ejecución finalizada por límite de generaciones."
            return

        # Solo se avanza una generación por paso visual.
        self.poblacion = evolucionar(self.poblacion, self.ciudades)
        self.generacion += 1

        actual_best = self.poblacion[0][:]
        actual_dist = distancia(self.ciudades, actual_best)
        self.avg_distance = sum(distancia(self.ciudades, r) for r in self.poblacion) / len(self.poblacion)

        # Ruta azul: solución candidata de la generación actual.
        # Permite ver movimiento aunque la mejor ruta global no cambie en cada paso.
        limite = min(30, len(self.poblacion))
        self.current_route = random.choice(self.poblacion[:limite])[:]

        if actual_dist < self.best_distance - MEJORA_MINIMA:
            self.prev_best_distance = self.best_distance
            self.best_distance = actual_dist
            self.best_route = actual_best
            self.current_route = actual_best[:]
            self.generaciones_sin_mejora = 0
            self.improvement_flash = 35
            self.agent_segment = 0
            self.agent_t = 0.0
            self.status_msg = f"Nueva mejor ruta encontrada en generación {self.generacion}: {self.best_distance:.2f} px"
        else:
            self.generaciones_sin_mejora += 1
            self.status_msg = (
                f"Evaluando generación {self.generacion}. "
                f"Sin mejora: {self.generaciones_sin_mejora}/{LIMITE_SIN_MEJORA}"
            )

        self.history_best.append(self.best_distance)
        self.history_avg.append(self.avg_distance)

        if self.generaciones_sin_mejora >= LIMITE_SIN_MEJORA:
            self.finished = True
            self.paused = True
            self.convergencia_detectada = True
            self.finish_reason = "Convergencia alcanzada"
            self.buttons[0].text = "INICIAR"
            self.status_msg = (
                f"Ruta óptima encontrada: sin mejora durante "
                f"{LIMITE_SIN_MEJORA} generaciones."
            )
            return

    def update_agent(self):
        if not self.best_route:
            return
        self.agent_t += AGENT_SPEED / 100.0
        if self.agent_t >= 1:
            self.agent_t = 0.0
            self.agent_segment = (self.agent_segment + 1) % len(self.best_route)

    def draw_background(self):
        self.screen.fill(FONDO)
        # Rejilla suave tipo mapa
        for x in range(0, MAP_W, 40):
            pygame.draw.line(self.screen, (18, 25, 43), (x, 0), (x, HEIGHT), 1)
        for y in range(0, HEIGHT, 40):
            pygame.draw.line(self.screen, (18, 25, 43), (0, y), (MAP_W, y), 1)
        pygame.draw.rect(self.screen, PANEL, (PANEL_X, 0, WIDTH - PANEL_X, HEIGHT))
        pygame.draw.line(self.screen, (50, 65, 95), (PANEL_X, 0), (PANEL_X, HEIGHT), 2)

    def draw_route(self, ruta, color, width=2, dashed=False):
        if not ruta:
            return
        puntos = [(self.ciudades[i].x, self.ciudades[i].y) for i in ruta]
        puntos.append((self.ciudades[ruta[0]].x, self.ciudades[ruta[0]].y))
        for i in range(len(puntos) - 1):
            if dashed:
                self.draw_dashed_line(puntos[i], puntos[i+1], color, width)
            else:
                pygame.draw.line(self.screen, color, puntos[i], puntos[i+1], width)

    def draw_dashed_line(self, start, end, color, width=1, dash=10):
        x1, y1 = start
        x2, y2 = end
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length == 0:
            return
        ux, uy = dx / length, dy / length
        steps = int(length // dash)
        for i in range(0, steps, 2):
            s = i * dash
            e = min((i + 1) * dash, length)
            pygame.draw.line(
                self.screen,
                color,
                (x1 + ux * s, y1 + uy * s),
                (x1 + ux * e, y1 + uy * e),
                width,
            )

    def draw_cities(self):
        for idx, c in enumerate(self.ciudades):
            pygame.draw.circle(self.screen, CIUDAD_BORDE, (c.x, c.y), 16)
            pygame.draw.circle(self.screen, CIUDAD, (c.x, c.y), 11)
            label = self.font_lg.render(c.nombre, True, FONDO)
            self.screen.blit(label, label.get_rect(center=(c.x, c.y - 1)))

            # Pequeño halo para ciudad actual del agente
            if self.best_route and idx == self.best_route[self.agent_segment]:
                pygame.draw.circle(self.screen, AMARILLO, (c.x, c.y), 22, 2)

    def draw_agent(self):
        if not self.best_route:
            return
        a_idx = self.best_route[self.agent_segment]
        b_idx = self.best_route[(self.agent_segment + 1) % len(self.best_route)]
        a = self.ciudades[a_idx]
        b = self.ciudades[b_idx]
        x = a.x + (b.x - a.x) * self.agent_t
        y = a.y + (b.y - a.y) * self.agent_t

        # Vehículo simple estilo marcador
        pygame.draw.circle(self.screen, AMARILLO, (int(x), int(y)), 13)
        pygame.draw.circle(self.screen, (90, 65, 15), (int(x), int(y)), 13, 2)
        pygame.draw.polygon(
            self.screen,
            FONDO,
            [(x + 7, y), (x - 5, y - 5), (x - 3, y), (x - 5, y + 5)]
        )

    def draw_title_map(self):
        title = self.font_xl.render("Ruta en evolución", True, TEXTO)
        self.screen.blit(title, (25, 20))
        subtitle = self.font_md.render("Azul = ruta candidata actual | Verde = mejor ruta encontrada", True, TEXTO_SUAVE)
        self.screen.blit(subtitle, (25, 56))

        if self.improvement_flash > 0:
            self.improvement_flash -= 1
            msg = self.font_lg.render("¡Mejora encontrada!", True, VERDE)
            pygame.draw.rect(self.screen, (25, 70, 55), (25, 92, 210, 34), border_radius=12)
            self.screen.blit(msg, (42, 98))

    def draw_panel(self):
        x = PANEL_X + 24
        y = 24
        title = self.font_xl.render("Panel del algoritmo", True, TEXTO)
        self.screen.blit(title, (x, y))
        y += 48

        self.card(x, y, 312, 118)
        self.metric(x + 18, y + 16, "Generación", f"{self.generacion}/{self.max_generaciones}", AZUL)
        self.metric(x + 168, y + 16, "Velocidad", f"x{self.speed_factor}", MORADO)
        self.metric(x + 18, y + 68, "Ciudades", str(NUM_CIUDADES), AMARILLO)
        self.metric(x + 168, y + 68, "Población", str(POBLACION_SIZE), VERDE)
        y += 138

        mejora = 0 if self.initial_distance == 0 else ((self.initial_distance - self.best_distance) / self.initial_distance) * 100
        self.card(x, y, 312, 164)
        self.draw_line_text(x + 18, y + 16, "Distancia inicial", f"{self.initial_distance:.2f} px", TEXTO_SUAVE, TEXTO)
        self.draw_line_text(x + 18, y + 46, "Mejor distancia", f"{self.best_distance:.2f} px", TEXTO_SUAVE, VERDE)
        self.draw_line_text(x + 18, y + 76, "Promedio población", f"{self.avg_distance:.2f} px", TEXTO_SUAVE, AZUL)
        self.draw_line_text(x + 18, y + 106, "Mejora", f"{mejora:.2f}%", TEXTO_SUAVE, AMARILLO)
        self.draw_line_text(x + 18, y + 136, "Sin mejora", f"{self.generaciones_sin_mejora}/{LIMITE_SIN_MEJORA}", TEXTO_SUAVE, ROJO if self.generaciones_sin_mejora > 0 else TEXTO)
        y += 184

        self.card(x, y, 312, 150)
        label = self.font_lg.render("Evolución", True, TEXTO)
        self.screen.blit(label, (x + 18, y + 12))
        self.draw_history_graph(pygame.Rect(x + 18, y + 45, 276, 86))
        y += 170

        self.card(x, y, 312, 102)
        label = self.font_lg.render("Estado", True, TEXTO)
        self.screen.blit(label, (x + 18, y + 12))
        self.wrap_text(self.status_msg, x + 18, y + 45, 280, self.font_sm, TEXTO_SUAVE)
        y += 120

        # Ruta corta en panel
        self.card(x, y, 312, 82)
        label = self.font_lg.render("Mejor ruta", True, TEXTO)
        self.screen.blit(label, (x + 18, y + 12))
        ruta = texto_ruta(self.ciudades, self.best_route)
        self.wrap_text(ruta, x + 18, y + 43, 280, self.font_mono, VERDE)

        for b in self.buttons:
            b.draw(self.screen)

    def card(self, x, y, w, h):
        pygame.draw.rect(self.screen, PANEL_2, (x, y, w, h), border_radius=18)
        pygame.draw.rect(self.screen, (55, 70, 100), (x, y, w, h), 1, border_radius=18)

    def metric(self, x, y, title, value, color):
        label = self.font_sm.render(title, True, TEXTO_SUAVE)
        val = self.font_lg.render(value, True, color)
        self.screen.blit(label, (x, y))
        self.screen.blit(val, (x, y + 20))

    def draw_line_text(self, x, y, left, right, c1, c2):
        l = self.font_md.render(left, True, c1)
        r = self.font_md.render(right, True, c2)
        self.screen.blit(l, (x, y))
        self.screen.blit(r, (x + 170, y))

    def draw_history_graph(self, rect):
        pygame.draw.rect(self.screen, (15, 22, 38), rect, border_radius=10)
        pygame.draw.rect(self.screen, (55, 70, 100), rect, 1, border_radius=10)
        if len(self.history_best) < 2:
            return

        data = self.history_best[-120:]
        mn, mx = min(data), max(data)
        if abs(mx - mn) < 0.0001:
            mx += 1

        pts = []
        for i, v in enumerate(data):
            px = rect.x + 8 + i * (rect.w - 16) / max(1, len(data) - 1)
            py = rect.y + rect.h - 8 - ((v - mn) / (mx - mn)) * (rect.h - 16)
            pts.append((px, py))
        if len(pts) > 1:
            pygame.draw.lines(self.screen, VERDE, False, pts, 3)

        min_label = self.font_sm.render(f"{mn:.1f}", True, TEXTO_SUAVE)
        self.screen.blit(min_label, (rect.x + 8, rect.y + rect.h - 22))

    def wrap_text(self, text, x, y, max_width, font, color):
        words = text.split(" ")
        line = ""
        yy = y
        for word in words:
            test = line + word + " "
            if font.size(test)[0] <= max_width:
                line = test
            else:
                self.screen.blit(font.render(line, True, color), (x, yy))
                yy += font.get_height() + 2
                line = word + " "
        if line:
            self.screen.blit(font.render(line, True, color), (x, yy))

    def draw_completion_overlay(self):
        if not self.finished:
            return

        mejora = 0 if self.initial_distance == 0 else ((self.initial_distance - self.best_distance) / self.initial_distance) * 100
        box = pygame.Rect(155, 235, 510, 210)

        overlay = pygame.Surface((box.w, box.h), pygame.SRCALPHA)
        overlay.fill((8, 12, 22, 225))
        self.screen.blit(overlay, box.topleft)
        color_borde = VERDE if self.convergencia_detectada else AMARILLO
        pygame.draw.rect(self.screen, color_borde, box, 3, border_radius=22)

        titulo = "RUTA ÓPTIMA ENCONTRADA" if self.convergencia_detectada else "RESULTADO FINAL"
        t = self.font_xl.render(titulo, True, color_borde)
        self.screen.blit(t, t.get_rect(center=(box.centerx, box.y + 42)))

        motivo = self.font_md.render(self.finish_reason, True, TEXTO_SUAVE)
        self.screen.blit(motivo, motivo.get_rect(center=(box.centerx, box.y + 78)))

        d = self.font_lg.render(f"Mejor distancia: {self.best_distance:.2f} px", True, TEXTO)
        self.screen.blit(d, d.get_rect(center=(box.centerx, box.y + 113)))

        s = self.font_lg.render(f"Generaciones sin mejora: {self.generaciones_sin_mejora}", True, TEXTO_SUAVE)
        self.screen.blit(s, s.get_rect(center=(box.centerx, box.y + 143)))

        m = self.font_lg.render(f"Mejora obtenida: {mejora:.2f}%", True, AMARILLO)
        self.screen.blit(m, m.get_rect(center=(box.centerx, box.y + 171)))

        ayuda = self.font_sm.render("Presiona R para reiniciar o N para generar otro mapa", True, TEXTO_SUAVE)
        self.screen.blit(ayuda, ayuda.get_rect(center=(box.centerx, box.y + 197)))

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    self.toggle_start()
                elif event.key == pygame.K_n:
                    self.new_map()
                elif event.key == pygame.K_r:
                    self.restart()
                elif event.key == pygame.K_v:
                    self.change_speed()
            for b in self.buttons:
                b.handle_event(event)

    def draw_help(self):
        help_text = "Atajos: ESPACIO iniciar/pausar   N nuevo mapa   R reiniciar   V velocidad"
        surf = self.font_sm.render(help_text, True, TEXTO_SUAVE)
        self.screen.blit(surf, (24, HEIGHT - 28))

    def run(self):
        while self.running:
            self.clock.tick(FPS)
            self.handle_events()
            self.update_algorithm()
            self.update_agent()

            self.draw_background()
            self.draw_title_map()

            if self.show_initial:
                self.draw_route(self.initial_route, LINEA_INICIAL, 1, dashed=True)
            self.draw_route(self.current_route, LINEA_ACTUAL, 2)
            self.draw_route(self.best_route, LINEA_MEJOR, 4)
            self.draw_cities()
            self.draw_agent()
            self.draw_help()
            self.draw_panel()
            self.draw_completion_overlay()

            pygame.display.flip()

        pygame.quit()


if __name__ == "__main__":
    GeneticGame().run()