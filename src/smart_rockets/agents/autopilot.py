"""Der regelbasierte Autopilot (klassische KI) mit evolvierbaren Konstanten.

Der Autopilot ist **kein** neuronales Netz und lernt nichts zur Laufzeit. Er besteht aus
festen Bausteinen der klassischen KI:

1. Wegpunkte aus einer A*-Suche (siehe ``planning``),
2. Geschwindigkeitsplanung mit Bremsprofil,
3. Ausweichen anhand von 8 Strahlen-Sensoren (Prioritätsregeln / Subsumption),
4. Kapsel-Umweg und Landeanflug als Verhaltensmodi,
5. Lageregelung mit einem PD-Regler,
6. Referenzflug aus einer Raum-Zeit-Planung (weicht beweglichen Hindernissen und Lasern
   zeitlich aus; nur in Levels mit solchen Hindernissen).

Die 36 freien Konstanten dieser Bausteine sind die **Gene**; der genetische Algorithmus
sucht ihre besten Werte. Das Genom wird dabei auf vielen verschiedenen Levels getestet, damit
der Autopilot auch unbekannte Levels fliegen kann.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from smart_rockets.ga.schema import GeneSpec, GenomeSchema
from smart_rockets.planning.analysis import LevelAnalysis
from smart_rockets.planning.spacetime import plan_timed
from smart_rockets.sim.constants import PHYSICS
from smart_rockets.sim.sensors import NUM_RAYS, RAY_DIRS, cast_rays
from smart_rockets.sim.swarm import Swarm

FloatArray = NDArray[np.float64]

MODE_CRUISE = 0
MODE_AVOID = 1
MODE_CAPSULE = 2
MODE_LANDING = 3
MAX_CORRECTION = 45.0  # px/s: upper bound of the position-error correction
MODE_NAMES = ("cruise", "avoid", "capsule", "landing")


def autopilot_schema() -> GenomeSchema:
    """Schema des Autopilot-Genoms (36 Gene; ältere Genome haben nur die ersten 32)."""
    genes = [
        GeneSpec("cruise_speed", 60.0, 260.0),
        GeneSpec("brake_factor", 2.0, 14.0),
        GeneSpec("wp_reach", 20.0, 90.0),
        GeneSpec("velocity_gain", 0.6, 4.0),
        GeneSpec("max_tilt", 0.25, 1.2),
        GeneSpec("att_kp", 1.0, 10.0),
        GeneSpec("att_kd", 0.2, 3.0),
    ]
    genes += [GeneSpec(f"ray_threshold_{i}", 30.0, 250.0) for i in range(NUM_RAYS)]
    genes += [GeneSpec(f"ray_gain_{i}", 0.0, 1.5) for i in range(NUM_RAYS)]
    genes += [
        GeneSpec("predict_s", 0.0, 1.0),
        GeneSpec("capsule_detour", 0.0, 300.0),
        GeneSpec("capsule_min_fuel", 0.0, 80.0),
        GeneSpec("align_tol", 10.0, 70.0),
        GeneSpec("landing_vy_target", 15.0, 62.0),
        GeneSpec("flare_alt", 10.0, 80.0),
        GeneSpec("landing_vx_gain", 0.3, 2.0),
        GeneSpec("speed_margin", 0.0, 1.0),
        GeneSpec("caution", 0.0, 1.0),
        GeneSpec("track_gain", 0.5, 4.0),
        GeneSpec("lead_s", 0.0, 0.8),
        GeneSpec("trust_radius", 40.0, 200.0),
        GeneSpec("plan_push", 0.0, 1.0),
    ]
    return GenomeSchema("autopilot", tuple(genes))


@dataclass(frozen=True)
class AutopilotParams:
    """Dekodierte Gene: ein Wert pro Rakete (Form (n,)) bzw. pro Strahl (Form (n, 8))."""

    cruise_speed: FloatArray
    brake_factor: FloatArray
    wp_reach: FloatArray
    velocity_gain: FloatArray
    max_tilt: FloatArray
    att_kp: FloatArray
    att_kd: FloatArray
    ray_threshold: FloatArray
    ray_gain: FloatArray
    predict_s: FloatArray
    capsule_detour: FloatArray
    capsule_min_fuel: FloatArray
    align_tol: FloatArray
    landing_vy_target: FloatArray
    flare_alt: FloatArray
    landing_vx_gain: FloatArray
    speed_margin: FloatArray
    caution: FloatArray
    track_gain: FloatArray
    lead_s: FloatArray
    trust_radius: FloatArray
    plan_push: FloatArray
    use_plan: NDArray[np.bool_]

    @staticmethod
    def from_genomes(schema: GenomeSchema, genomes: FloatArray) -> AutopilotParams:
        """Zerlegt eine Genom-Matrix (n, 36) in benannte Parameter-Arrays.

        Genome mit nur 32 Genen (ältere Champions) fliegen ohne Raum-Zeit-Plan wie früher.
        """
        col = {name: i for i, name in enumerate(schema.names)}

        def one(name: str) -> FloatArray:
            return np.asarray(genomes[:, col[name]], dtype=np.float64)

        n = genomes.shape[0]
        has_plan = "track_gain" in col and genomes.shape[1] > col["track_gain"]

        def optional(name: str, default: float) -> FloatArray:
            return one(name) if has_plan else np.full(n, default, dtype=np.float64)

        def many(prefix: str) -> FloatArray:
            return np.stack([one(f"{prefix}_{i}") for i in range(NUM_RAYS)], axis=1)

        return AutopilotParams(
            cruise_speed=one("cruise_speed"),
            brake_factor=one("brake_factor"),
            wp_reach=one("wp_reach"),
            velocity_gain=one("velocity_gain"),
            max_tilt=one("max_tilt"),
            att_kp=one("att_kp"),
            att_kd=one("att_kd"),
            ray_threshold=many("ray_threshold"),
            ray_gain=many("ray_gain"),
            predict_s=one("predict_s"),
            capsule_detour=one("capsule_detour"),
            capsule_min_fuel=one("capsule_min_fuel"),
            align_tol=one("align_tol"),
            landing_vy_target=one("landing_vy_target"),
            flare_alt=one("flare_alt"),
            landing_vx_gain=one("landing_vx_gain"),
            speed_margin=one("speed_margin"),
            caution=one("caution"),
            track_gain=optional("track_gain", 2.0),
            lead_s=optional("lead_s", 0.3),
            trust_radius=optional("trust_radius", 100.0),
            plan_push=optional("plan_push", 0.3),
            use_plan=np.full(n, has_plan, dtype=np.bool_),
        )


class AutopilotController:
    """Berechnet für einen ``Swarm`` die Steuerbefehle aller Raketen (vektorisiert)."""

    def __init__(self, swarm: Swarm, analysis: LevelAnalysis, params: AutopilotParams) -> None:
        self.swarm = swarm
        self.analysis = analysis
        self.params = params
        n = swarm.n
        self.waypoint_index = np.zeros(n, dtype=np.int64)
        self.actions = np.zeros((n, 2), dtype=np.float64)
        self.mode = np.zeros(n, dtype=np.int64)
        self.avoid_ticks = np.zeros(n, dtype=np.float64)
        self.decisions = np.zeros(n, dtype=np.float64)
        self.plan = plan_timed(swarm.level) if bool(params.use_plan.any()) else None

    def act(self) -> FloatArray:
        """Gibt die Aktionen für den nächsten Tick zurück (neu berechnet alle 3 Ticks)."""
        if self.swarm.tick % PHYSICS.control_period == 0:
            self._decide()
        return self.actions

    # ----------------------------------------------------------------------------

    def _decide(self) -> None:
        sw = self.swarm
        lvl = sw.level
        p = self.params
        an = self.analysis
        n = sw.n
        pos = np.stack([sw.x, sw.y], axis=1)
        vel = np.stack([sw.vx, sw.vy], axis=1)
        last = len(an.waypoints) - 1

        # 1) Wegpunkte weiterschalten
        idx = self.waypoint_index
        wp = an.waypoints[idx]
        dist = np.hypot(wp[:, 0] - pos[:, 0], wp[:, 1] - pos[:, 1])
        reach = np.where(an.waypoint_is_target[idx], an.waypoint_reach[idx], p.wp_reach)
        advance = (dist < reach) & (idx < last)
        # A checkpoint waypoint is only left once the checkpoint has really been captured
        needs_cp = an.waypoint_is_target[idx] & (idx < last)
        cp_ok = sw.next_target > self._target_index_of_waypoint(idx)
        advance &= ~needs_cp | cp_ok
        self.waypoint_index = np.where(advance, idx + 1, idx)
        idx = self.waypoint_index
        wp = an.waypoints[idx]

        # Raum-Zeit-Plan: Referenzposition/-geschwindigkeit zur aktuellen Zeit
        timed = np.zeros(n, dtype=np.bool_)
        if self.plan is not None:
            t_now = sw.time
            ref_pos, _ = self.plan.sample(t_now)
            ref_vel = self.plan.velocity_many(t_now + p.lead_s)
            err_plan = np.hypot(pos[:, 0] - ref_pos[0], pos[:, 1] - ref_pos[1])
            approach = np.array(an.targets[-1])
            d_app = np.hypot(pos[:, 0] - approach[0], pos[:, 1] - approach[1])
            cps_done = sw.next_target >= len(lvl.checkpoints)
            reach_last = np.maximum(an.waypoint_reach[last], p.wp_reach)
            at_approach = cps_done & (d_app < reach_last) & p.use_plan
            clamp = np.where(
                p.use_plan, np.minimum(self.waypoint_index, last - 1), self.waypoint_index
            )
            self.waypoint_index = np.where(at_approach, last, clamp)
            idx = self.waypoint_index
            wp = an.waypoints[idx]
            timed = p.use_plan & (idx < last) & (err_plan < p.trust_radius)

        landing = idx >= last
        target = wp.copy()
        speed_cap = np.full(n, 1.0e9)
        mode = np.where(landing, MODE_LANDING, MODE_CRUISE)

        # 2) Kapsel-Umweg (nicht im Landeanflug)
        if sw.collected.shape[1] > 0:
            caps = np.array(lvl.capsules, dtype=np.float64)
            cdx = caps[None, :, 0] - pos[:, None, 0]
            cdy = caps[None, :, 1] - pos[:, None, 1]
            cdist = np.hypot(cdx, cdy)
            cdist = np.where(sw.collected, np.inf, cdist)
            nearest = cdist.argmin(axis=1)
            nearest_d = cdist[np.arange(n), nearest]
            take = (
                (nearest_d < p.capsule_detour)
                & (sw.fuel > p.capsule_min_fuel)
                & ~landing
                & ~timed
                & (sw.alive)
            )
            target = np.where(take[:, None], caps[nearest], target)
            mode = np.where(take, MODE_CAPSULE, mode)

        # 3) landing approach: first above the pad, then descend
        pad = np.array([lvl.pad_x, lvl.pad_y])
        ex = lvl.pad_x - pos[:, 0]
        alt = lvl.pad_y - pos[:, 1]
        aligned = np.abs(ex) < p.align_tol
        descend = landing & aligned
        target_landing = np.stack([np.full(n, pad[0]), np.where(descend, pad[1], wp[:, 1])], axis=1)
        target = np.where(landing[:, None], target_landing, target)

        # Strahlen-Sensoren (Hindernisse zum vorhergesagten Zeitpunkt)
        horizon = sw.time + p.predict_s
        rays = cast_rays(lvl, pos[:, 0], pos[:, 1], horizon, PHYSICS.rocket_radius)
        own_speed = np.hypot(vel[:, 0], vel[:, 1])
        threshold = p.ray_threshold + (p.speed_margin * own_speed)[:, None]
        closeness = np.clip(1.0 - rays / np.maximum(threshold, 1.0), 0.0, 1.0)
        # ignore the downward ray while approaching the pad
        downward = RAY_DIRS[:, 1] > 0.3
        ignore = (landing & (np.abs(ex) < lvl.pad_w * 0.6))[:, None] & downward[None, :]
        closeness = np.where(ignore, 0.0, closeness)

        to = target - pos
        d = np.maximum(np.hypot(to[:, 0], to[:, 1]), 1e-6)
        direction = to / d[:, None]
        is_target_wp = an.waypoint_is_target[idx] | landing
        brake_speed = p.brake_factor * np.sqrt(d)
        speed = np.where(is_target_wp, np.minimum(p.cruise_speed, brake_speed), p.cruise_speed)
        speed = np.minimum(speed, speed_cap)
        speed = speed * (1.0 - 0.7 * p.caution * closeness.max(axis=1))
        v_des = direction * speed[:, None]
        if self.plan is not None:
            correction = p.track_gain[:, None] * (ref_pos[None, :] - pos)
            norm = np.maximum(np.hypot(correction[:, 0], correction[:, 1]), 1e-9)
            correction = correction * np.minimum(1.0, MAX_CORRECTION / norm)[:, None]
            v_timed = ref_vel + correction
            v_des = np.where(timed[:, None], v_timed, v_des)

        # Landung: eigenes Geschwindigkeitsprofil
        vx_land = np.clip(p.landing_vx_gain * ex, -p.cruise_speed, p.cruise_speed)
        vy_profile = np.clip(alt * 0.9, 8.0, p.landing_vy_target)
        vy_land = np.where(descend, vy_profile, np.clip(0.8 * (wp[:, 1] - pos[:, 1]), -60.0, 60.0))
        flare = landing & descend & (alt < p.flare_alt)
        vx_land = np.where(flare, 0.0, vx_land)
        v_des = np.where(landing[:, None], np.stack([vx_land, vy_land], axis=1), v_des)

        # 4) avoidance: distance thresholds grow with own speed
        push = -(closeness * p.ray_gain) @ RAY_DIRS
        push = push * np.where(timed, p.plan_push, 1.0)[:, None]
        v_des = v_des + push * p.cruise_speed[:, None]
        pushed = np.hypot(push[:, 0], push[:, 1]) > 0.25
        mode = np.where(pushed & (mode != MODE_LANDING), MODE_AVOID, mode)

        # 5) Sollbeschleunigung -> Sollwinkel und Schub
        a_des = p.velocity_gain[:, None] * (v_des - vel)
        t_x = a_des[:, 0]
        t_y = a_des[:, 1] - PHYSICS.gravity
        tilt_limit = np.where(flare, np.minimum(p.max_tilt, 0.08), p.max_tilt)
        angle_des = np.clip(np.arctan2(t_x, -t_y), -tilt_limit, tilt_limit)
        err = angle_des - sw.angle
        # Altitude control has priority: thrust chosen so the vertical component fits.
        vertical = -t_y / (PHYSICS.thrust_accel * np.maximum(np.cos(sw.angle), 0.35))
        align = np.clip(np.cos(err), 0.0, 1.0)
        thrust = np.clip(vertical, 0.0, 1.0) * align
        turn = np.clip(p.att_kp * err - p.att_kd * sw.omega, -1.0, 1.0)

        alive = sw.alive
        self.actions = np.stack([thrust * alive, turn * alive], axis=1)
        self.mode = mode
        self.decisions += alive
        self.avoid_ticks += alive & (mode == MODE_AVOID)
        _ = n

    def _target_index_of_waypoint(self, idx: NDArray[np.int64]) -> NDArray[np.int64]:
        """Index des Ziels (Checkpoint k bzw. Anflugpunkt) zu dem Wegpunkt gehört."""
        cumulative = np.cumsum(self.analysis.waypoint_is_target) - 1
        return np.asarray(cumulative[idx], dtype=np.int64)

    def avoid_fraction(self) -> FloatArray:
        return np.asarray(self.avoid_ticks / np.maximum(self.decisions, 1.0), dtype=np.float64)
