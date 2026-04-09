"""
Cook-Torrance PBR Renderer
- Ambient Occlusion（height-based 局部遮蔽）
- SSS 近似（wrap diffuse，模擬次表面散射）
- AO / SSS 參數存入 LightConfig，隨 metadata 一起序列化
"""

import torch
import torch.nn.functional as F
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
import math


@dataclass
class DirectionalLight:
    direction: torch.Tensor   # (3,) normalized
    intensity: float = 1.0
    color: torch.Tensor = None  # (3,) RGB

    def __post_init__(self):
        if self.color is None:
            self.color = torch.ones(3)
        self.direction = F.normalize(self.direction.float(), dim=0)
        self.color = self.color.float()


@dataclass
class LightConfig:
    key_light: DirectionalLight = None
    fill_light: DirectionalLight = None
    ambient: float = 0.02
    extra_lights: List[DirectionalLight] = field(default_factory=list)
    ao_strength: float = 0.0
    ao_radius: int = 5
    sss_wrap: float = 0.0

    def all_lights(self) -> List[DirectionalLight]:
        lights = []
        if self.key_light is not None:
            lights.append(self.key_light)
        if self.fill_light is not None:
            lights.append(self.fill_light)
        lights.extend(self.extra_lights)
        return lights

    def to_dict(self) -> dict:
        d = {"ambient": float(self.ambient), "num_lights": len(self.all_lights()),
             "ao_strength": float(self.ao_strength), "ao_radius": int(self.ao_radius),
             "sss_wrap": float(self.sss_wrap)}
        for i, l in enumerate(self.all_lights()):
            d[f"light_{i}_dir"] = l.direction.cpu().numpy().tolist()
            d[f"light_{i}_intensity"] = float(l.intensity)
            d[f"light_{i}_color"] = l.color.cpu().numpy().tolist()
        return d


def random_light_config(rng: Optional[np.random.Generator] = None) -> LightConfig:
    if rng is None:
        rng = np.random.default_rng()

    def light_color():
        mode = rng.choice(['warm', 'neutral', 'cool'], p=[0.5, 0.3, 0.2])
        if mode == 'warm':
            return torch.tensor([1.0, rng.uniform(0.88, 0.96), rng.uniform(0.75, 0.88)])
        elif mode == 'cool':
            return torch.tensor([rng.uniform(0.85, 0.95), rng.uniform(0.9, 1.0), 1.0])
        else:
            v = rng.uniform(0.92, 1.0)
            return torch.tensor([v, v, v])

    # Key light
    elevation = rng.uniform(15, 75)
    azimuth = rng.uniform(0, 360)
    el_rad = np.radians(elevation)
    az_rad = np.radians(azimuth)
    key_dir = torch.tensor([
        np.cos(el_rad) * np.cos(az_rad),
        np.cos(el_rad) * np.sin(az_rad),
        np.sin(el_rad),
    ], dtype=torch.float32)
    key_intensity = rng.uniform(3.0, 8.0)
    key_light = DirectionalLight(key_dir, key_intensity, light_color())

    # Fill light (70%)
    fill_light = None
    if rng.random() < 0.7:
        fill_dir = -key_dir + torch.from_numpy(
            rng.standard_normal(3).astype(np.float32)) * 0.4
        fill_intensity = key_intensity * rng.uniform(0.03, 0.10)
        fill_light = DirectionalLight(fill_dir, fill_intensity, light_color())

    # Rim light (30%)
    extras = []
    if rng.random() < 0.3:
        rim_el = rng.uniform(5, 30)
        rim_az = azimuth + rng.uniform(120, 240)
        rim_dir = torch.tensor([
            np.cos(np.radians(rim_el)) * np.cos(np.radians(rim_az)),
            np.cos(np.radians(rim_el)) * np.sin(np.radians(rim_az)),
            np.sin(np.radians(rim_el)),
        ], dtype=torch.float32)
        rim_intensity = key_intensity * rng.uniform(0.02, 0.08)
        extras.append(DirectionalLight(rim_dir, rim_intensity, light_color()))

    ambient = rng.uniform(0.003, 0.015)
    ao_strength = rng.uniform(0.3, 0.7)
    ao_radius = int(rng.choice([3, 5, 7, 9]))
    sss_wrap = rng.uniform(0.05, 0.25)

    return LightConfig(
        key_light=key_light,
        fill_light=fill_light,
        ambient=ambient,
        extra_lights=extras,
        ao_strength=ao_strength,
        ao_radius=ao_radius,
        sss_wrap=sss_wrap,
    )


def _compute_height_ao(
    height: torch.Tensor,   # (H, W, 1)
    radius: int = 5,
    strength: float = 0.5,
) -> torch.Tensor:
    """
    Height-based AO：低於局部平均的區域被遮蔽。
    Returns: (H, W, 1) [0, 1]  1=無遮蔽, 0=完全遮蔽
    """
    h = height[..., 0]  # (H, W)
    k = 2 * radius + 1
    pad = radius
    kernel = torch.ones(1, 1, k, k, device=h.device, dtype=h.dtype) / (k * k)
    h_pad = F.pad(h.unsqueeze(0).unsqueeze(0), [pad] * 4, mode='reflect')
    h_avg = F.conv2d(h_pad, kernel).squeeze(0).squeeze(0)
    # delta > 0 → 此像素低於鄰域平均 → 被遮蔽
    delta = (h_avg - h).clamp(min=0.0)
    ao = (1.0 - strength * delta * 12.0).clamp(0.15, 1.0)
    return ao.unsqueeze(-1)


def build_tbn_from_perpixel_normals(
    pixel_normals: torch.Tensor,
) -> torch.Tensor:
    device = pixel_normals.device
    N = F.normalize(pixel_normals, dim=-1)

    up = torch.tensor([0.0, 1.0, 0.0], device=device)
    dot = (N * up.view(1, 1, 3)).sum(-1, keepdim=True).abs()
    alt = torch.tensor([1.0, 0.0, 0.0], device=device)
    ref = torch.where(dot > 0.99,
                      alt.view(1, 1, 3).expand_as(N),
                      up.view(1, 1, 3).expand_as(N))

    T = F.normalize(torch.cross(ref, N, dim=-1), dim=-1)
    B = F.normalize(torch.cross(N, T, dim=-1), dim=-1)

    tbn = torch.stack([T, B, N], dim=-1)
    return tbn


def cook_torrance_render(
    basecolor: torch.Tensor,    # (H, W, 3) [0,1]
    normal: torch.Tensor,       # (H, W, 3) [-1,1] tangent-space
    roughness: torch.Tensor,    # (H, W, 1) [0,1]
    metallic: torch.Tensor,     # (H, W, 1) [0,1]
    height: torch.Tensor,       # (H, W, 1) [0,1]
    tbn: torch.Tensor,          # (H, W, 3, 3)
    light_config: LightConfig,
    view_dir: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    device = basecolor.device
    H, W = basecolor.shape[:2]

    if view_dir is None:
        view_dir = torch.tensor([0.0, 0.0, 1.0], device=device)
    V = F.normalize(view_dir, dim=0).view(1, 1, 3)

    micro_n = F.normalize(normal, dim=-1)
    world_n = torch.einsum('hwij,hwj->hwi', tbn, micro_n)
    world_n = F.normalize(world_n, dim=-1)

    alpha = roughness.clamp(0.04, 1.0) ** 2
    F0_dielectric = torch.full((H, W, 3), 0.04, device=device)
    F0 = metallic * basecolor + (1 - metallic) * F0_dielectric

    color = torch.full((H, W, 3), light_config.ambient, device=device) * basecolor

    sss_wrap = light_config.sss_wrap

    for light in light_config.all_lights():
        L = light.direction.to(device).view(1, 1, 3)
        light_color = light.color.to(device).view(1, 1, 3) * light.intensity

        H_vec = F.normalize(L + V, dim=-1)
        NdotL_raw = (world_n * L).sum(-1, keepdim=True)
        NdotL = NdotL_raw.clamp(min=0.0)
        NdotV = (world_n * V).sum(-1, keepdim=True).clamp(min=1e-6)
        NdotH = (world_n * H_vec).sum(-1, keepdim=True).clamp(min=1e-6)
        VdotH = (V * H_vec).sum(-1, keepdim=True).clamp(min=1e-6)

        lit_mask = (NdotL_raw > 0.0).float()

        # GGX NDF
        a2 = alpha ** 2
        denom = NdotH ** 2 * (a2 - 1.0) + 1.0
        D = a2 / (math.pi * denom ** 2 + 1e-8)

        # Smith G
        k = (roughness.clamp(0.04, 1.0) + 1.0) ** 2 / 8.0
        G1_V = NdotV / (NdotV * (1 - k) + k + 1e-8)
        G1_L = NdotL / (NdotL * (1 - k) + k + 1e-8)
        G = G1_V * G1_L

        # Fresnel
        F_spec = F0 + (1 - F0) * (1 - VdotH).clamp(0, 1) ** 5

        specular = D * G * F_spec / (4 * NdotL.clamp(min=1e-6) * NdotV + 1e-8)
        kd = (1.0 - F_spec) * (1.0 - metallic)

        # SSS wrap diffuse：讓光線在 terminator 附近柔和延伸
        NdotL_wrap = ((NdotL_raw + sss_wrap) / (1.0 + sss_wrap)).clamp(min=0.0)
        diffuse = kd * basecolor / math.pi

        color = color + (diffuse * NdotL_wrap + specular * NdotL * lit_mask) * light_color

    # Height-based AO
    if light_config.ao_strength > 0.01:
        ao = _compute_height_ao(height, light_config.ao_radius, light_config.ao_strength)
        color = color * ao

    # ACES tone mapping
    exposure = 1.0
    color = color * exposure
    a = 2.51
    b = 0.03
    c = 2.43
    d = 0.59
    e = 0.14
    color = (color * (a * color + b)) / (color * (c * color + d) + e)

    return color.clamp(0.0, 1.0)


def render_baked_texture(
    basecolor: torch.Tensor,
    normal: torch.Tensor,
    roughness: torch.Tensor,
    metallic: torch.Tensor,
    height: torch.Tensor,
    perpixel_normals: torch.Tensor,
    light_config: Optional[LightConfig] = None,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[torch.Tensor, LightConfig]:
    if rng is None:
        rng = np.random.default_rng()
    if light_config is None:
        light_config = random_light_config(rng)

    tbn = build_tbn_from_perpixel_normals(perpixel_normals)

    baked = cook_torrance_render(
        basecolor, normal, roughness, metallic, height,
        tbn, light_config,
    )
    return baked, light_config


if __name__ == "__main__":
    print("Renderer v3 Test")
    H, W = 256, 256
    bc = torch.rand(H, W, 3)
    nm = torch.randn(H, W, 3)
    nm[..., 2] = nm[..., 2].abs() + 0.5
    nm = F.normalize(nm, dim=-1)
    ro = torch.full((H, W, 1), 0.5)
    me = torch.zeros(H, W, 1)
    he = torch.full((H, W, 1), 0.5)
    ppn = torch.zeros(H, W, 3)
    ppn[..., 2] = 1.0

    baked, cfg = render_baked_texture(bc, nm, ro, me, he, ppn)
    print(f"  baked: {baked.shape}, range=[{baked.min():.3f}, {baked.max():.3f}]")
    print(f"  ao_strength={cfg.ao_strength:.2f}, sss_wrap={cfg.sss_wrap:.2f}")
    print(f"  ambient={cfg.ambient:.3f}, key_intensity={cfg.key_light.intensity:.2f}")
    print(f"  num_lights={len(cfg.all_lights())}")
    print("  OK")
