from __future__ import annotations

from dataclasses import dataclass, field


MAX_HEALTH = 170


@dataclass(slots=True)
class PlayerState:
    """Snapshot of one player's state read from Tekken 7 process memory."""

    health_percent: int = 100
    damage_taken: int = 0
    hit_damage: int = 0
    move_id: int = 0
    move_timer: int = 0
    recovery: int = 0
    hit_outcome: int = 0
    attack_type: int = 0
    simple_move_state: int = 0
    stun_type: int = 0
    complex_move_state: int = 0
    power_crush: int = 0
    jump_flags: int = 0
    rage_flag: int = 0
    char_id: int = 0
    input_attack: int = 0
    input_direction: int = 0
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    current_side: int = 0
    attack_damage: int = 0
    attack_startup: int = 0
    attack_startup_end: int = 0

    # Unverified fields (from dump_struct_v2 analysis, added for PPO_11)
    is_hittable: int = 0       # 0x0390: suspect active-frames / hittable flag
    is_actionable: int = 0     # 0x051C: suspect can-input / recovery-done flag
    frame_advantage: int = 0   # 0x0638: suspect frame advantage (signed)
    stun_frames: int = 0       # 0x08DC: suspect hitstun/blockstun counter

    @property
    def health(self) -> int:
        """Health in [0, MAX_HEALTH] derived from 0x1508 health_percent."""
        return max(0, round(self.health_percent * MAX_HEALTH / 100))

    @property
    def health_ratio(self) -> float:
        return max(0.0, min(1.0, self.health_percent / 100.0))

    @property
    def is_attacking(self) -> bool:
        return self.simple_move_state in (3, 4, 5)

    @property
    def is_blocking(self) -> bool:
        return self.simple_move_state in (12, 13)

    @property
    def is_getting_hit(self) -> bool:
        return self.simple_move_state in (6, 7, 8, 9, 10, 11)

    @property
    def is_airborne(self) -> bool:
        return self.jump_flags != 0

    @property
    def has_rage(self) -> bool:
        return self.rage_flag != 0


@dataclass(slots=True)
class GameState:
    """Full snapshot of the game state for one frame."""

    p1: PlayerState = field(default_factory=PlayerState)
    p2: PlayerState = field(default_factory=PlayerState)
    frame_count: int = 0
    facing: int = 0
    timer: int = 0
    p1_combo_counter: int = 0
    p1_combo_damage: int = 0
    p2_combo_counter: int = 0
    p2_combo_damage: int = 0
    p1_round_wins: int = 0
    p2_round_wins: int = 0
    is_valid: bool = False

    @property
    def distance(self) -> float:
        dx = self.p1.x - self.p2.x
        dy = self.p1.y - self.p2.y
        return (dx**2 + dy**2) ** 0.5

    @property
    def round_over(self) -> bool:
        return self.p1.health <= 0 or self.p2.health <= 0
