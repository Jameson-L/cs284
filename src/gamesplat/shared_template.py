"""Differentiable Gaussian instances with shared or independent templates."""

import math

import torch
from torch import nn

SH_C0 = .28209479177387814


def quaternion_product(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw*bw-ax*bx-ay*by-az*bz, aw*bx+ax*bw+ay*bz-az*by,
                        aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw], -1)


def rotation_quaternion(vector):
    angle = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    return torch.cat([torch.cos(angle/2), vector*(.5*torch.sinc(angle/(2*math.pi)))], -1)


def quaternion_rotation(q):
    q = torch.nn.functional.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], -1).reshape(*q.shape[:-1], 3, 3)


def bounded_rotation(value, degrees):
    return value/torch.sqrt(1+value.square().sum(-1, keepdim=True))*math.radians(degrees)


def canonical_gaussians(world, rotation, translation, scale, quaternion, gain):
    """Invert the fitter's instance transform and base color gain."""
    inverse = quaternion * quaternion.new_tensor([1, -1, -1, -1])
    return {
        **world,
        "means": (world["means"] - translation) @ rotation / scale,
        "scales": world["scales"] - scale.log(),
        "quats": quaternion_product(inverse, world["quats"]),
        "features_dc": (world["features_dc"] - (.5*gain - .5)/SH_C0) / gain,
        "features_rest": world["features_rest"] / gain,
    }


class InstancedGaussianParameters(nn.Module):
    """Sharing is the only difference between the two matched optimization arms.

    The canonical template is expressed in the source's world coordinates.
    Instance zero fixes the registration/lighting gauge; other instance poses
    and low-frequency appearance fields are jointly estimated from photographs.
    `items()` materializes ordinary 3DGS parameters, suitable for direct export.
    """

    def __init__(self, original, retained, source, rotations, translations, scales,
                 centers, frames, extents, uv, gains, shared=True,
                 translation_limit=.1, angle_limit=5., independent_harmonics=False,
                 independent_geometry=False, tangent_offset_limit=.5, normal_offset_limit=.1,
                 scale_limit=1.5, rotation_limit=15., opacity_limit=4.,
                 light_gain_limit=.3, light_bias_limit=.1, geometry_regularization=.0001,
                 color_regularization=.00001, lighting_regularization=.0001, *,
                 canonical_template=None):
        super().__init__()
        self.names = tuple(original)
        self.shared = shared
        template = (canonical_template if canonical_template is not None
                    else {name: value[source] for name, value in original.items()})
        self.instances, self.count = len(rotations), len(template["means"])
        self.template_count = 1 if shared and not independent_geometry else self.instances
        self.color_count = 1 if shared else self.instances
        self.harmonic_count = self.instances if independent_harmonics else self.color_count
        self.translation_limit, self.angle_limit = translation_limit, angle_limit
        self.offset_bounds = (tangent_offset_limit, tangent_offset_limit, normal_offset_limit)
        self.scale_limit, self.rotation_limit, self.opacity_limit = scale_limit, rotation_limit, opacity_limit
        self.light_gain_limit, self.light_bias_limit = light_gain_limit, light_bias_limit
        self.regularization_weights = (geometry_regularization, color_regularization, lighting_regularization)
        device, dtype = original["means"].device, original["means"].dtype
        tensor = lambda a: torch.as_tensor(a, device=device, dtype=dtype)
        for name, value in original.items():
            self.register_buffer("background_"+name, value[retained].detach().clone())
            copies = (self.harmonic_count if name == "features_rest" else
                      self.color_count if name == "features_dc" else self.template_count)
            shape = (copies,)+(1,)*value.ndim
            self.register_buffer("template_"+name, template[name].detach()[None].repeat(shape))
        for name, value in (("rotations", rotations), ("translations", translations), ("instance_scale", scales),
                            ("centers", centers), ("frames", frames), ("extents", extents),
                            ("base_gain", gains)):
            self.register_buffer(name, tensor(value))
        import cv2

        rotation_vectors = torch.stack([tensor(cv2.Rodrigues(r.detach().cpu().numpy())[0].ravel())
                                        for r in self.rotations])
        self.register_buffer("base_rotation_quaternions", rotation_quaternion(rotation_vectors))
        self.register_buffer("template_index", torch.zeros(self.instances, dtype=torch.long, device=device)
                             if self.template_count == 1 else torch.arange(self.instances, device=device))
        self.register_buffer("color_index", torch.zeros(self.instances, dtype=torch.long, device=device)
                             if shared else torch.arange(self.instances, device=device))
        self.register_buffer("harmonic_index", torch.zeros(self.instances, dtype=torch.long, device=device)
                             if self.harmonic_count == 1 else torch.arange(self.instances, device=device))
        mask = torch.ones(self.instances, 1, device=device, dtype=dtype); mask[0] = 0
        self.register_buffer("instance_mask", mask)
        self.register_buffer("radius", template["scales"].exp().max(-1).values.detach())
        uv = tensor(uv)-.5
        self.register_buffer("lighting_basis", torch.stack([torch.ones_like(uv[:, 0]), uv[:, 0], uv[:, 1],
                                                            uv[:, 0]*uv[:, 1]], -1))
        options = {"device": device, "dtype": dtype}
        shape = (self.template_count, self.count)
        self.colors = nn.Parameter(torch.zeros(self.color_count, self.count, 3, **options))
        self.harmonics = nn.Parameter(torch.zeros_like(self.template_features_rest))
        self.offset = nn.Parameter(torch.zeros(*shape, 3, **options))
        self.log_size = nn.Parameter(torch.zeros(*shape, 3, **options))
        self.orientation = nn.Parameter(torch.zeros(*shape, 3, **options))
        self.alpha = nn.Parameter(torch.zeros(*shape, 1, **options))
        self.pose_translation = nn.Parameter(torch.zeros(self.instances, 3, **options))
        self.pose_rotation = nn.Parameter(torch.zeros(self.instances, 3, **options))
        self.light_gain = nn.Parameter(torch.zeros(self.instances, 4, 3, **options))
        self.light_bias = nn.Parameter(torch.zeros(self.instances, 4, 3, **options))

    def _pose(self):
        rotation_vector = torch.einsum("mji,mi->mj", self.frames,
                                      bounded_rotation(self.pose_rotation, self.angle_limit)*self.instance_mask)
        q_delta = rotation_quaternion(rotation_vector)
        delta = quaternion_rotation(q_delta)
        rotation = delta@self.rotations
        shift_local = (self.pose_translation.tanh()*self.instance_mask
                       *self.extents[:, None]*self.translation_limit)
        shift = torch.einsum("mji,mi->mj", self.frames, shift_local)
        translation = self.centers+shift+torch.einsum("mij,mj->mi", delta, self.translations-self.centers)
        return rotation, translation, q_delta

    def _appearance(self):
        coefficients = self.light_gain.tanh()*self.light_gain_limit*self.instance_mask[:, :, None]
        if hasattr(self, "instance_lighting_basis"):
            log_gain = torch.einsum("mnf,mfc->mnc", self.instance_lighting_basis, coefficients)
            bias = self.light_bias_limit*torch.einsum("mnf,mfc->mnc", self.instance_lighting_basis,
                                  self.light_bias.tanh()*self.instance_mask[:, :, None])
        else:
            log_gain = torch.einsum("nf,mfc->mnc", self.lighting_basis, coefficients)
            bias = self.light_bias_limit*torch.einsum("nf,mfc->mnc", self.lighting_basis,
                                  self.light_bias.tanh()*self.instance_mask[:, :, None])
        gain = self.base_gain[:, None]*log_gain.exp()
        return gain, bias

    @torch.no_grad()
    def set_independent_instance(self, instance, world_parameters, uv):
        """Initialize a source-free control from its own receiver representation."""
        if self.shared or not 0 < instance < self.instances:
            raise ValueError("Custom instance initialization requires independent non-source parameters")
        rotation, translation, scale = self.rotations[instance], self.translations[instance], self.instance_scale[instance]
        gain = self.base_gain[instance]
        canonical = canonical_gaussians(
            world_parameters, rotation, translation, scale, self.base_rotation_quaternions[instance], gain,
        )
        for name, value in canonical.items():
            if value.shape != getattr(self, "template_"+name)[instance].shape:
                raise ValueError("Custom instance does not match the fixed Gaussian budget")
            getattr(self, "template_"+name)[instance].copy_(value)
        if not hasattr(self, "instance_radius"):
            self.register_buffer("instance_radius", self.radius[None].repeat(self.template_count, 1))
            self.register_buffer("instance_lighting_basis", self.lighting_basis[None].repeat(self.instances, 1, 1))
        self.instance_radius[instance] = canonical["scales"].exp().max(-1).values
        uv = torch.as_tensor(uv, device=gain.device, dtype=gain.dtype)-.5
        self.instance_lighting_basis[instance] = torch.stack([torch.ones_like(uv[:, 0]), uv[:, 0], uv[:, 1],
                                                             uv[:, 0]*uv[:, 1]], -1)

    def __getitem__(self, name):
        base = getattr(self, "template_"+name)
        index = self.template_index
        if name == "means":
            bound = base.new_tensor(self.offset_bounds)
            radius = self.instance_radius if hasattr(self, "instance_radius") else self.radius[None]
            local = self.offset.tanh()*radius[..., None]*bound
            canonical = base+local@self.frames[0].T
            rotation, translation, _ = self._pose()
            copies = torch.einsum("mij,mnj->mni", rotation, canonical[index])*self.instance_scale[:, None, None]
            copies = copies+translation[:, None]
        elif name == "scales":
            canonical = base+self.log_size.tanh()*math.log(self.scale_limit)
            copies = canonical[index]+self.instance_scale.log()[:, None, None]
        elif name == "quats":
            local_rotation = bounded_rotation(self.orientation, self.rotation_limit)@self.frames[0].T
            canonical = quaternion_product(rotation_quaternion(local_rotation), base)
            # Incremental rotations are differentiable and left-composed.
            _, _, q_delta = self._pose()
            instance_q = quaternion_product(q_delta, self.base_rotation_quaternions)
            copies = quaternion_product(instance_q[:, None], canonical[index])
        elif name == "features_dc":
            gain, bias = self._appearance()
            copies = gain*(base+self.colors)[self.color_index]+(.5*gain+bias-.5)/SH_C0
        elif name == "features_rest":
            gain, _ = self._appearance()
            copies = gain[:, :, None]*(base+self.harmonics)[self.harmonic_index]
        elif name == "opacities":
            copies = (base+self.alpha.tanh()*self.opacity_limit)[index]
        else:
            copies = base[index]
        return torch.cat([getattr(self, "background_"+name), copies.flatten(0, 1)], 0)

    def items(self):
        return ((name, self[name]) for name in self.names)

    def regularization(self):
        geometry = sum(v.tanh().square().mean() for v in
                       (self.offset, self.log_size, self.orientation, self.alpha,
                        self.pose_translation, self.pose_rotation))
        harmonic_penalty = self.harmonics.square().mean() if self.harmonics.numel() else self.colors.new_zeros(())
        appearance = self.colors.square().mean()+.1*harmonic_penalty
        lighting = self.light_gain.tanh().square().mean()+self.light_bias.tanh().square().mean()
        a, b, c = self.regularization_weights
        return a*geometry+b*appearance+c*lighting

    def materialize(self):
        return {k: v.detach().clone() for k, v in self.items()}
