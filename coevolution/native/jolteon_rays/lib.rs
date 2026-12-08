//! Batched ray queries on Jolteon's BVH4 for coevolution's cage baker (C ABI, loaded with ctypes).
//!
//! Built by `coevolution/jolteon_rays.py` against the `jolteon-bvh` and `jolteon-ir` crates of
//! https://github.com/wrong-nebula/jolteon (MIT). Only `std` besides those two.
//!
//! All coordinates are f32 in whatever frame the caller built the scene in (the Python side
//! uses a unit box around the high poly). Barycentrics follow Jolteon and Moller-Trumbore:
//! `hit = (1 - u - v) * v0 + u * v1 + v * v2`. A face index is the caller's own row of `faces`.

use jolteon_bvh::SceneBvh;
use jolteon_ir::{Mesh, Ray, Scene, SceneObject, Vec3};
use std::sync::Arc;

pub struct Handle {
    bvh: SceneBvh,
    /// Unit geometric normal of every input face (zero for a degenerate one).
    normals: Vec<Vec3>,
    /// The input faces, for shading with per-vertex data.
    indices: Vec<[u32; 3]>,
}

/// A raw output pointer that worker threads write disjoint ranges of.
#[derive(Clone, Copy)]
struct Out<T>(*mut T);
unsafe impl<T> Send for Out<T> {}
unsafe impl<T> Sync for Out<T> {}

impl<T> Out<T> {
    #[inline(always)]
    unsafe fn set(self, i: usize, value: T) {
        *self.0.add(i) = value;
    }
}

#[derive(Clone, Copy)]
struct In<T>(*const T);
unsafe impl<T> Send for In<T> {}
unsafe impl<T> Sync for In<T> {}

impl<T: Copy> In<T> {
    #[inline(always)]
    unsafe fn at(self, i: usize) -> T {
        *self.0.add(i)
    }
    #[inline(always)]
    unsafe fn slice<'a>(self, first: usize, len: usize) -> &'a [T] {
        std::slice::from_raw_parts(self.0.add(first), len)
    }
}

impl In<f32> {
    #[inline(always)]
    unsafe fn vec3(self, i: usize) -> Vec3 {
        Vec3::new(*self.0.add(3 * i), *self.0.add(3 * i + 1), *self.0.add(3 * i + 2))
    }
    #[inline(always)]
    unsafe fn get(self, i: usize) -> f32 {
        *self.0.add(i)
    }
}

fn worker_count(threads: usize, n: usize) -> usize {
    let wanted = if threads == 0 {
        std::thread::available_parallelism().map(|p| p.get()).unwrap_or(1)
    } else {
        threads
    };
    wanted.clamp(1, (n / 4096).max(1))
}

/// Run `body(first, last)` over `[0, n)` split into contiguous ranges, one per worker.
/// Returns the sum of what the bodies return (a ray count).
fn in_ranges<F>(n: usize, threads: usize, body: F) -> u64
where
    F: Fn(usize, usize) -> u64 + Sync,
{
    let workers = worker_count(threads, n);
    if workers <= 1 {
        return body(0, n);
    }
    let per = n.div_ceil(workers);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|w| {
                let body = &body;
                let first = (w * per).min(n);
                let last = ((w + 1) * per).min(n);
                scope.spawn(move || body(first, last))
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or(0)).sum()
    })
}

/// # Safety
/// `verts` holds `3 * n_verts` floats and `faces` `3 * n_faces` indices below `n_verts`.
#[no_mangle]
pub unsafe extern "C" fn jr_scene_new(
    verts: *const f32,
    n_verts: usize,
    faces: *const u32,
    n_faces: usize,
) -> *mut Handle {
    let v = std::slice::from_raw_parts(verts, 3 * n_verts);
    let f = std::slice::from_raw_parts(faces, 3 * n_faces);
    let positions: Vec<Vec3> = v.chunks_exact(3).map(|p| Vec3::new(p[0], p[1], p[2])).collect();
    let indices: Vec<[u32; 3]> = f.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();

    let normals = indices
        .iter()
        .map(|&[a, b, c]| {
            let (a, b, c) = (a as usize, b as usize, c as usize);
            if a >= positions.len() || b >= positions.len() || c >= positions.len() {
                return Vec3::new(0.0, 0.0, 0.0);
            }
            let n = (positions[b] - positions[a]).cross(positions[c] - positions[a]);
            let len = n.len();
            if len > 0.0 { n * (1.0 / len) } else { Vec3::new(0.0, 0.0, 0.0) }
        })
        .collect();

    let kept = indices.clone();
    let mut mesh = Mesh { name: "coevolution".to_string(), positions, indices, ..Default::default() };
    mesh.recompute_bounds();
    let mut scene = Scene::default();
    scene.meshes.push(Arc::new(mesh));
    scene.objects.push(SceneObject::new(0, "coevolution", 0));
    let bvh = SceneBvh::build(&scene, true, 0);
    Box::into_raw(Box::new(Handle { bvh, normals, indices: kept }))
}

/// # Safety
/// `handle` came from `jr_scene_new` and is not used afterwards.
#[no_mangle]
pub unsafe extern "C" fn jr_scene_free(handle: *mut Handle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

/// Triangles the BVH holds (the input's, less the degenerate ones Jolteon leaves out).
///
/// # Safety
/// `handle` came from `jr_scene_new`.
#[no_mangle]
pub unsafe extern "C" fn jr_scene_triangles(handle: *const Handle) -> usize {
    (*handle).bvh.tris.len()
}

/// Nearest hit of each ray within `(0, tfar)`. `out_face` is -1 on a miss.
///
/// # Safety
/// `origins` and `dirs` hold `3 * n` floats, `tfar` and every output `n` elements.
#[no_mangle]
pub unsafe extern "C" fn jr_first_hit(
    handle: *const Handle,
    n: usize,
    origins: *const f32,
    dirs: *const f32,
    tfar: *const f32,
    out_face: *mut i32,
    out_t: *mut f32,
    out_u: *mut f32,
    out_v: *mut f32,
    threads: usize,
) -> u64 {
    let scene = &*handle;
    let (origins, dirs, tfar) = (In(origins), In(dirs), In(tfar));
    let (out_face, out_t, out_u, out_v) = (Out(out_face), Out(out_t), Out(out_u), Out(out_v));
    in_ranges(n, threads, |first, last| {
        for i in first..last {
            let ray = Ray::new(origins.vec3(i), dirs.vec3(i), 0.0, tfar.get(i));
            match scene.bvh.intersect_closest(&ray) {
                Some(hit) => {
                    let face = scene.bvh.tris[hit.tri_idx as usize].local_tri_idx;
                    out_face.set(i, face as i32);
                    out_t.set(i, hit.t);
                    out_u.set(i, hit.u);
                    out_v.set(i, hit.v);
                }
                None => {
                    out_face.set(i, -1);
                    out_t.set(i, 0.0);
                    out_u.set(i, 0.0);
                    out_v.set(i, 0.0);
                }
            }
        }
        (last - first) as u64
    })
}

struct CageParams {
    distance: f32,
    /// How far down the ray a crossing of the low poly still counts as another part.
    limit: f32,
    /// Length of the whole ray.
    total: f32,
    max_crossings: u32,
    max_skips: u32,
    min_normal_dot: f32,
    eps: f32,
}

/// One cage ray: `(hit as (face, distance from the top, u, v), where below the top it began)`.
#[inline(always)]
fn cage_ray(
    high: &Handle,
    low: Option<&Handle>,
    point: Vec3,
    c: Vec3,
    p: &CageParams,
    rays: &mut u64,
) -> (Option<(i32, f32, f32, f32)>, f32) {
    let top = point + c * p.distance;
    let down = c * -1.0;

    let mut start = 0.0f32;
    if let Some(low) = low {
        for _ in 0..p.max_crossings {
            if p.limit - start <= p.eps {
                break;
            }
            *rays += 1;
            match low.bvh.intersect_closest(&Ray::new(top + down * start, down, 0.0, p.limit - start)) {
                Some(hit) => start += hit.t + p.eps,
                None => break,
            }
        }
        start = start.min(p.limit);
    }

    let mut at = start;
    for _ in 0..=p.max_skips {
        if p.total - at <= p.eps {
            break;
        }
        *rays += 1;
        match high.bvh.intersect_closest(&Ray::new(top + down * at, down, 0.0, p.total - at)) {
            None => break,
            Some(hit) => {
                let face = high.bvh.tris[hit.tri_idx as usize].local_tri_idx as usize;
                if high.normals[face].dot(c) > p.min_normal_dot {
                    return (Some((face as i32, at + hit.t, hit.u, hit.v)), start);
                }
                at += hit.t + p.eps;
            }
        }
    }
    (None, start)
}

/// The whole cage ray of each sample, in one pass: where it starts so that it is past other
/// parts of the low poly (`low`, may be null), then the first high-poly hit that faces the cage.
///
/// The ray of sample `i` runs from `points[i] + distance * cage[i]` along `-cage[i]` for
/// `distance * (1 + inward_frac)`. `out_s` is the hit's distance from the ray's top, `out_start`
/// how far below the top the ray began. Semantics match `cage_ray_bake.other_part_start` and
/// `cage_ray_bake.first_front_hit`. Returns the number of rays traced.
///
/// # Safety
/// `points` and `cage` hold `3 * n` floats and every output `n` elements.
#[no_mangle]
pub unsafe extern "C" fn jr_cage_cast(
    high: *const Handle,
    low: *const Handle,
    n: usize,
    points: *const f32,
    cage: *const f32,
    distance: f32,
    inward_frac: f32,
    own_margin: f32,
    max_crossings: u32,
    max_skips: u32,
    min_normal_dot: f32,
    eps: f32,
    out_face: *mut i32,
    out_s: *mut f32,
    out_u: *mut f32,
    out_v: *mut f32,
    out_start: *mut f32,
    threads: usize,
) -> u64 {
    let high = &*high;
    let low = if low.is_null() { None } else { Some(&*low) };
    let (points, cage) = (In(points), In(cage));
    let (out_face, out_s, out_u, out_v, out_start) =
        (Out(out_face), Out(out_s), Out(out_u), Out(out_v), Out(out_start));
    let limit = (1.0 - own_margin) * distance;
    let total = distance * (1.0 + inward_frac.max(0.0));

    let params = CageParams { distance, limit, total, max_crossings, max_skips, min_normal_dot, eps };
    in_ranges(n, threads, |first, last| {
        let mut rays = 0u64;
        for i in first..last {
            let (hit, start) = cage_ray(high, low, points.vec3(i), cage.vec3(i), &params, &mut rays);
            out_start.set(i, start);
            let (face, s, u, v) = hit.unwrap_or((-1, 0.0, 0.0, 0.0));
            out_face.set(i, face);
            out_s.set(i, s);
            out_u.set(i, u);
            out_v.set(i, v);
        }
        rays
    })
}

// ---------------------------------------------------------------------------
// Atlas bake: UV rasteriser, cage ray + shading per sample, accumulation
// ---------------------------------------------------------------------------

/// Twice the signed area of (a, b, p), evaluated from the edge's smaller endpoint so that
/// `edge(a, b, p) == -edge(b, a, p)` exactly: two triangles sharing an edge then agree on
/// which side of it a sample is, and no sample is lost or taken twice.
#[inline(always)]
fn edge(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> f64 {
    if (a[0], a[1]) <= (b[0], b[1]) {
        (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    } else {
        -((a[0] - b[0]) * (p[1] - b[1]) - (a[1] - b[1]) * (p[0] - b[0]))
    }
}

/// A sample exactly on an edge belongs to the triangle on one side of it only.
#[inline(always)]
fn owns(a: [f64; 2], b: [f64; 2], sign: f64) -> bool {
    let (dx, dy) = ((b[0] - a[0]) * sign, (b[1] - a[1]) * sign);
    dy > 0.0 || (dy == 0.0 && dx > 0.0)
}

/// The samples of one triangle, by row, column and sub-sample: `emit(texel, w0, w1)`.
///
/// `t` is the triangle in texel units (x right, y down). Texel (column c, row r) has
/// `ss * ss` samples at `(c + (i + 0.5) / ss, r + (j + 0.5) / ss)`.
#[inline(always)]
fn raster_face<F: FnMut(u32, f32, f32)>(t: &[f64], size: u32, ss: u32, mut emit: F) {
    let (v0, v1, v2) = ([t[0], t[1]], [t[2], t[3]], [t[4], t[5]]);
    let area = edge(v1, v2, v0);
    if !(area.abs() > 1e-14) || !area.is_finite() {
        return;
    }
    let sign = if area > 0.0 { 1.0 } else { -1.0 };
    let (own0, own1, own2) = (owns(v1, v2, sign), owns(v2, v0, sign), owns(v0, v1, sign));
    let min_x = v0[0].min(v1[0]).min(v2[0]);
    let max_x = v0[0].max(v1[0]).max(v2[0]);
    let min_y = v0[1].min(v1[1]).min(v2[1]);
    let max_y = v0[1].max(v1[1]).max(v2[1]);
    let last = size as f64 - 1.0;
    if max_x < 0.0 || max_y < 0.0 || min_x > size as f64 || min_y > size as f64 {
        return;
    }
    let (c0, c1) = (min_x.floor().clamp(0.0, last) as u32, max_x.floor().clamp(0.0, last) as u32);
    let (r0, r1) = (min_y.floor().clamp(0.0, last) as u32, max_y.floor().clamp(0.0, last) as u32);
    let step = 1.0 / ss as f64;
    let inv = 1.0 / area;
    for r in r0..=r1 {
        for c in c0..=c1 {
            for j in 0..ss {
                let py = r as f64 + (j as f64 + 0.5) * step;
                for i in 0..ss {
                    let p = [c as f64 + (i as f64 + 0.5) * step, py];
                    let e0 = edge(v1, v2, p) * sign;
                    let e1 = edge(v2, v0, p) * sign;
                    let e2 = edge(v0, v1, p) * sign;
                    let inside = (e0 > 0.0 || (e0 == 0.0 && own0))
                        && (e1 > 0.0 || (e1 == 0.0 && own1))
                        && (e2 > 0.0 || (e2 == 0.0 && own2));
                    if inside {
                        emit(r * size + c, (e0 * sign * inv) as f32, (e1 * sign * inv) as f32);
                    }
                }
            }
        }
    }
}

/// How many samples each triangle of a UV layout covers. Returns their sum.
///
/// # Safety
/// `tris` holds `6 * n_faces` doubles (x0, y0, x1, y1, x2, y2 in texels, y down) and
/// `out_counts` `n_faces` elements.
#[no_mangle]
pub unsafe extern "C" fn jr_raster_count(
    tris: *const f64,
    n_faces: usize,
    size: u32,
    supersample: u32,
    out_counts: *mut u32,
    threads: usize,
) -> u64 {
    let tris = In(tris);
    let out = Out(out_counts);
    let ss = supersample.max(1);
    in_ranges(n_faces, threads, |first, last| {
        let mut total = 0u64;
        for f in first..last {
            let t = tris.slice(6 * f, 6);
            let mut count = 0u32;
            raster_face(t, size, ss, |_, _, _| count += 1);
            out.set(f, count);
            total += count as u64;
        }
        total
    })
}

/// The samples of faces `[face_first, face_last)`, face by face. Sample `k` of face `f` goes
/// to row `starts[f] - base + k` of the outputs, with `starts` the running sum of
/// `jr_raster_count`'s counts.
///
/// # Safety
/// As `jr_raster_count`; `starts` holds `n_faces` offsets and the outputs have room for every
/// sample of the range (`out_w` two floats per sample).
#[no_mangle]
pub unsafe extern "C" fn jr_raster_fill(
    tris: *const f64,
    face_first: usize,
    face_last: usize,
    size: u32,
    supersample: u32,
    starts: *const u64,
    base: u64,
    out_texel: *mut u32,
    out_face: *mut i32,
    out_w: *mut f32,
    threads: usize,
) -> u64 {
    let (tris, starts) = (In(tris), In(starts));
    let (out_texel, out_face, out_w) = (Out(out_texel), Out(out_face), Out(out_w));
    let ss = supersample.max(1);
    in_ranges(face_last.saturating_sub(face_first), threads, |first, last| {
        let mut total = 0u64;
        for f in (face_first + first)..(face_first + last) {
            let t = tris.slice(6 * f, 6);
            let mut at = (starts.at(f) - base) as usize;
            raster_face(t, size, ss, |texel, w0, w1| {
                out_texel.set(at, texel);
                out_face.set(at, f as i32);
                out_w.set(2 * at, w0);
                out_w.set(2 * at + 1, w1);
                at += 1;
                total += 1;
            });
        }
        total
    })
}

#[inline(always)]
fn cross64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline(always)]
fn dot64(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline(always)]
fn to64(v: Vec3) -> [f64; 3] {
    [v.x as f64, v.y as f64, v.z as f64]
}

/// `world` as a unit tangent-space vector of the frame (normal `n`, tangent `t`, bitangent
/// `sign * cross(n, t)`): the exact inverse of the per-fragment decode `normalize(x t + y b + z n)`,
/// kept in the outer hemisphere; flat where the frame has no volume.
#[inline(always)]
fn encode_tangent(world: Vec3, n: Vec3, t: Vec3, sign: f32) -> [f32; 3] {
    let (nw, nn, tt, sign) = (to64(world), to64(n), to64(t), sign as f64);
    let n_x_t = cross64(nn, tt);
    let bb = [sign * n_x_t[0], sign * n_x_t[1], sign * n_x_t[2]];
    let b_x_n = cross64(bb, nn);
    let det = dot64(tt, b_x_n);
    if det.abs() > 1e-12 {
        let x = dot64(b_x_n, nw) / det;
        let y = dot64(n_x_t, nw) / det;
        let z = (dot64(cross64(tt, bb), nw) / det).max(1e-4);
        let len = (x * x + y * y + z * z).sqrt();
        if len > 0.0 && len.is_finite() {
            return [(x / len) as f32, (y / len) as f32, (z / len) as f32];
        }
    }
    [0.0, 0.0, 1.0]
}

/// The cage ray of every atlas sample and, when `tangents` is given, the high poly's normal
/// at the hit as a unit tangent-space vector (flat on a miss).
///
/// Sample `i` lies on low-poly face `face[i]` with weights `(w[2i], w[2i+1], rest)` on its
/// corners. `corners`, `corner_dirs` and `tangents` hold three vectors per face, `face_dirs`
/// and `tangent_sign` one value per face. The cage direction is the interpolated corner
/// direction, or the face's where that folds over (or always, with `cage_face_mode`). The
/// shading normal is interpolated from `hp_vertex_normals` when given (the face normal where
/// that turns away from it), else the face normal. The encoding inverts the per-fragment decode
/// `normalize(x * T + y * B + z * N)` with `B = sign * cross(N, T)` exactly, like
/// `cage_atlas_bake.encode_tangent_space`. Returns the number of rays traced.
///
/// # Safety
/// Array sizes as described; `out_vec` (three floats per sample) may be null with `tangents`.
#[no_mangle]
pub unsafe extern "C" fn jr_atlas_shade(
    high: *const Handle,
    low: *const Handle,
    n: usize,
    face: *const i32,
    w: *const f32,
    corners: *const f32,
    corner_dirs: *const f32,
    face_dirs: *const f32,
    tangents: *const f32,
    tangent_sign: *const f32,
    hp_vertex_normals: *const f32,
    cage_face_mode: u32,
    distance: f32,
    inward_frac: f32,
    own_margin: f32,
    max_crossings: u32,
    max_skips: u32,
    min_normal_dot: f32,
    eps: f32,
    out_face: *mut i32,
    out_u: *mut f32,
    out_v: *mut f32,
    out_vec: *mut f32,
    threads: usize,
) -> u64 {
    let high = &*high;
    let low = if low.is_null() { None } else { Some(&*low) };
    let shade = !tangents.is_null() && !out_vec.is_null();
    let smooth = !hp_vertex_normals.is_null();
    let (face, w) = (In(face), In(w));
    let (corners, corner_dirs, face_dirs) = (In(corners), In(corner_dirs), In(face_dirs));
    let (tangents, tangent_sign, vertex_normals) = (In(tangents), In(tangent_sign), In(hp_vertex_normals));
    let (out_face, out_u, out_v, out_vec) = (Out(out_face), Out(out_u), Out(out_v), Out(out_vec));
    let params = CageParams {
        distance,
        limit: (1.0 - own_margin) * distance,
        total: distance * (1.0 + inward_frac.max(0.0)),
        max_crossings,
        max_skips,
        min_normal_dot,
        eps,
    };

    in_ranges(n, threads, |first, last| {
        let mut rays = 0u64;
        for i in first..last {
            let f = face.at(i) as usize;
            let (w0, w1) = (w.get(2 * i), w.get(2 * i + 1));
            let w2 = 1.0 - w0 - w1;
            let point = corners.vec3(3 * f) * w0 + corners.vec3(3 * f + 1) * w1 + corners.vec3(3 * f + 2) * w2;
            let face_dir = face_dirs.vec3(f);
            let frame_n = corner_dirs.vec3(3 * f) * w0 + corner_dirs.vec3(3 * f + 1) * w1 + corner_dirs.vec3(3 * f + 2) * w2;
            let mut cage = face_dir;
            if cage_face_mode == 0 {
                let len = frame_n.len();
                if len >= 1e-9 {
                    let unit = frame_n * (1.0 / len);
                    if unit.dot(face_dir) >= 0.05 {
                        cage = unit;
                    }
                }
            }

            let (hit, _) = cage_ray(high, low, point, cage, &params, &mut rays);
            let (hit_face, _, u, v) = hit.unwrap_or((-1, 0.0, 0.0, 0.0));
            out_face.set(i, hit_face);
            out_u.set(i, u);
            out_v.set(i, v);
            if !shade {
                continue;
            }
            let mut vec = [0.0f32, 0.0, 1.0];
            if hit_face >= 0 {
                let hf = hit_face as usize;
                let geo = high.normals[hf];
                let mut world = geo;
                if smooth {
                    let [a, b, c] = high.indices[hf];
                    let s = vertex_normals.vec3(a as usize) * (1.0 - u - v)
                        + vertex_normals.vec3(b as usize) * u
                        + vertex_normals.vec3(c as usize) * v;
                    let len = s.len();
                    if len > 1e-30 {
                        let s = s * (1.0 / len);
                        if s.dot(geo) > 0.0 {
                            world = s;
                        }
                    }
                }
                let tt = tangents.vec3(3 * f) * w0 + tangents.vec3(3 * f + 1) * w1 + tangents.vec3(3 * f + 2) * w2;
                vec = encode_tangent(world, frame_n, tt, tangent_sign.get(f));
            }
            out_vec.set(3 * i, vec[0]);
            out_vec.set(3 * i + 1, vec[1]);
            out_vec.set(3 * i + 2, vec[2]);
        }
        rays
    })
}

/// Add each sample to its texel: `acc[texel] += values[i]` (`channels` floats each, when
/// `values` is given) and `count[texel] += 1` (when `count` is given), for every sample, or with
/// `mask` only for those where it is not negative.
///
/// # Safety
/// `texel` holds `n` texel indices; `values` (may be null) `channels * n` floats with `acc`
/// `channels` per texel; `count` (may be null) one per texel; `mask` (may be null) `n` elements.
#[no_mangle]
pub unsafe extern "C" fn jr_accumulate(
    n: usize,
    texel: *const u32,
    values: *const f32,
    channels: usize,
    mask: *const i32,
    acc: *mut f32,
    count: *mut u16,
) {
    for i in 0..n {
        if !mask.is_null() && *mask.add(i) < 0 {
            continue;
        }
        let t = *texel.add(i) as usize;
        if !values.is_null() && !acc.is_null() {
            for k in 0..channels {
                *acc.add(channels * t + k) += *values.add(channels * i + k);
            }
        }
        if !count.is_null() {
            let c = count.add(t);
            *c = (*c).saturating_add(1);
        }
    }
}

/// Conservative rasterisation of the island borders: every texel that a triangle overlaps but
/// that has no sample yet (`covered` 0) gets one sample, at the point of the triangle nearest to
/// the texel's centre. A texel several triangles overlap takes the nearest one (the lowest face
/// index on a tie). Overlap is the exact separating-axis test of the texel's square against the
/// triangle. `out_face` must come in as -1 and `out_dist2` as +infinity; `out_w` gets the
/// weights of the triangle's first two corners. Returns how many texels were given a sample.
///
/// # Safety
/// As `jr_raster_count`; `covered`, `out_face` and `out_dist2` hold `size * size` elements and
/// `out_w` twice that.
#[no_mangle]
pub unsafe extern "C" fn jr_raster_border(
    tris: *const f64,
    n_faces: usize,
    size: u32,
    covered: *const u8,
    out_face: *mut i32,
    out_dist2: *mut f64,
    out_w: *mut f32,
) -> u64 {
    let r = size as usize;
    let last = size as f64 - 1.0;
    for f in 0..n_faces {
        let t = std::slice::from_raw_parts(tris.add(6 * f), 6);
        let v = [[t[0], t[1]], [t[2], t[3]], [t[4], t[5]]];
        let area = edge(v[1], v[2], v[0]);
        if !(area.abs() > 1e-14) || !area.is_finite() {
            continue;
        }
        let sign = if area > 0.0 { 1.0 } else { -1.0 };
        let min_x = v[0][0].min(v[1][0]).min(v[2][0]);
        let max_x = v[0][0].max(v[1][0]).max(v[2][0]);
        let min_y = v[0][1].min(v[1][1]).min(v[2][1]);
        let max_y = v[0][1].max(v[1][1]).max(v[2][1]);
        if max_x <= 0.0 || max_y <= 0.0 || min_x >= size as f64 || min_y >= size as f64 {
            continue;
        }
        let c0 = min_x.floor().clamp(0.0, last) as usize;
        let c1 = (max_x.ceil() - 1.0).clamp(0.0, last) as usize;
        let r0 = min_y.floor().clamp(0.0, last) as usize;
        let r1 = (max_y.ceil() - 1.0).clamp(0.0, last) as usize;
        // Half the L1 length of each edge function's gradient: how far it can rise over a texel.
        let edges = [(1usize, 2usize), (2, 0), (0, 1)];
        let reach = edges.map(|(a, b)| 0.5 * ((v[b][0] - v[a][0]).abs() + (v[b][1] - v[a][1]).abs()));
        for row in r0..=r1 {
            for col in c0..=c1 {
                let tex = row * r + col;
                if *covered.add(tex) != 0 {
                    continue;
                }
                let p = [col as f64 + 0.5, row as f64 + 0.5];
                let e = edges.map(|(a, b)| edge(v[a], v[b], p) * sign);
                if !(e[0] + reach[0] > 0.0 && e[1] + reach[1] > 0.0 && e[2] + reach[2] > 0.0) {
                    continue;
                }
                let (d2, w0, w1) = closest_on_triangle(&v, p, e, area * sign);
                let best = out_dist2.add(tex);
                if d2 < *best {
                    *best = d2;
                    *out_face.add(tex) = f as i32;
                    *out_w.add(2 * tex) = w0 as f32;
                    *out_w.add(2 * tex + 1) = w1 as f32;
                }
            }
        }
    }
    let mut set = 0u64;
    for t in 0..r * r {
        if *out_face.add(t) >= 0 {
            set += 1;
        }
    }
    set
}

/// The point of triangle `v` nearest to `p`: `(squared distance, weight of corner 0, of corner 1)`.
/// `e` holds the sign-corrected edge functions of `p` (opposite corners 0, 1, 2) and `area` the
/// positive doubled area. Inside, the barycentrics; outside, the nearest point of the nearest
/// edge (edges in the order 01, 12, 20, the first on a tie).
#[inline(always)]
fn closest_on_triangle(v: &[[f64; 2]; 3], p: [f64; 2], e: [f64; 3], area: f64) -> (f64, f64, f64) {
    let (w0, w1) = (e[0] / area, e[1] / area);
    if w0 >= 0.0 && w1 >= 0.0 && 1.0 - w0 - w1 >= 0.0 {
        return (0.0, w0, w1);
    }
    let mut best = (f64::INFINITY, 0.0, 0.0);
    for (a, b) in [(0usize, 1usize), (1, 2), (2, 0)] {
        let (dx, dy) = (v[b][0] - v[a][0], v[b][1] - v[a][1]);
        let len2 = dx * dx + dy * dy;
        let t = if len2 > 0.0 { (((p[0] - v[a][0]) * dx + (p[1] - v[a][1]) * dy) / len2).clamp(0.0, 1.0) } else { 0.0 };
        let (qx, qy) = (v[a][0] + t * dx - p[0], v[a][1] + t * dy - p[1]);
        let d2 = qx * qx + qy * qy;
        if d2 < best.0 {
            let mut w = [0.0f64; 3];
            w[a] = 1.0 - t;
            w[b] = t;
            best = (d2, w[0], w[1]);
        }
    }
    best
}

// ---------------------------------------------------------------------------
// Shading with the high poly's textures
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Tex {
    data: *const u8,
    w: usize,
    h: usize,
    c: usize,
}
// Images are only read, by every worker.
unsafe impl Send for Tex {}
unsafe impl Sync for Tex {}

fn srgb_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    for (i, v) in lut.iter_mut().enumerate() {
        let c = i as f32 / 255.0;
        *v = if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) };
    }
    lut
}

/// Bilinear, repeat-wrapped read of an 8-bit image (row 0 = v 1) as `cage_atlas_bake.sample_texture`.
/// With `srgb` the first three channels are made linear before filtering. Returns the channels read.
#[inline(always)]
unsafe fn bilinear(t: &Tex, u: f64, v: f64, srgb: bool, lut: &[f32; 256], out: &mut [f32; 4]) -> usize {
    let x = u * t.w as f64 - 0.5;
    let y = (1.0 - v) * t.h as f64 - 0.5;
    let (xf, yf) = (x.floor(), y.floor());
    let (fx, fy) = ((x - xf) as f32, (y - yf) as f32);
    let x0 = (xf as i64).rem_euclid(t.w as i64) as usize;
    let y0 = (yf as i64).rem_euclid(t.h as i64) as usize;
    let (x1, y1) = ((x0 + 1) % t.w, (y0 + 1) % t.h);
    let colour = t.c.min(3);
    let c = t.c.min(4);
    for k in 0..c {
        let read = |row: usize, col: usize| {
            let b = *t.data.add((row * t.w + col) * t.c + k);
            if srgb && k < colour { lut[b as usize] } else { b as f32 * (1.0 / 255.0) }
        };
        let top = read(y0, x0) * (1.0 - fx) + read(y0, x1) * fx;
        let bottom = read(y1, x0) * (1.0 - fx) + read(y1, x1) * fx;
        out[k] = top * (1.0 - fy) + bottom * fy;
    }
    c
}

/// `cage_atlas_bake._fit_channels` for one value: grey to RGB(A), grey + alpha to RGBA, RGB to RGBA.
#[inline(always)]
fn fit(v: &[f32; 4], c: usize, want: usize) -> [f32; 4] {
    let mut o = [1.0f32; 4];
    if c == want {
        o[..c].copy_from_slice(&v[..c]);
    } else if c == 1 {
        for k in 0..want.min(3) {
            o[k] = v[0];
        }
        if want < 4 {
            o[want.saturating_sub(1)] = v[0];
        }
    } else if c == 2 {
        if want >= 2 {
            for k in 0..want - 1 {
                o[k] = v[0];
            }
            o[want - 1] = v[1];
        } else {
            o[0] = v[0];
        }
    } else if c < want {
        o[..c].copy_from_slice(&v[..c]);
    } else {
        o[..want].copy_from_slice(&v[..want]);
    }
    o
}

/// What each hit writes when the high poly has textures: its normal, perturbed by its normal map
/// in its own tangent frame and written in the low poly's (`out_vec`, when `lp_tangents` is
/// given), and its other maps (`out_maps[m]`, `map_channels[m]` floats per sample, linear for
/// sRGB maps). Misses write nothing. Images are 8-bit; `map_image[m * n_mat + mat]` and
/// `normal_image[mat]` index them (-1: none, the factor alone, or a flat normal). Factors hold
/// four floats per map and material, already fitted to the map's channels.
///
/// # Safety
/// Array sizes as described; `high` came from `jr_scene_new` with the same faces as
/// `hp_corner_uv`, `hp_face_material` and `hp_tangents` describe.
#[no_mangle]
pub unsafe extern "C" fn jr_shade_hits(
    high: *const Handle,
    n: usize,
    lp_face: *const i32,
    lp_w: *const f32,
    hit_face: *const i32,
    hit_u: *const f32,
    hit_v: *const f32,
    lp_corner_normals: *const f32,
    lp_tangents: *const f32,
    lp_sign: *const f32,
    hp_vertex_normals: *const f32,
    hp_corner_uv: *const f64,
    hp_face_material: *const u32,
    hp_tangents: *const f32,
    hp_sign: *const f32,
    green_down: u32,
    images: *const *const u8,
    image_w: *const u32,
    image_h: *const u32,
    image_c: *const u32,
    n_mat: usize,
    normal_image: *const i32,
    n_maps: usize,
    map_image: *const i32,
    map_srgb: *const u32,
    map_channels: *const u32,
    map_factor: *const f32,
    out_vec: *mut f32,
    out_maps: *const *mut f32,
    threads: usize,
) {
    let high = &*high;
    let lut = srgb_lut();
    let tex = |i: i32| -> Option<Tex> {
        if i < 0 {
            return None;
        }
        let i = i as usize;
        Some(Tex { data: *images.add(i), w: *image_w.add(i) as usize, h: *image_h.add(i) as usize, c: *image_c.add(i) as usize })
    };
    let (lp_face, lp_w, hit_face, hit_u, hit_v) = (In(lp_face), In(lp_w), In(hit_face), In(hit_u), In(hit_v));
    let (corner_n, lp_t, lp_s) = (In(lp_corner_normals), In(lp_tangents), In(lp_sign));
    let (vn, cuv, fmat) = (In(hp_vertex_normals), In(hp_corner_uv), In(hp_face_material));
    let (hp_t, hp_s) = (In(hp_tangents), In(hp_sign));
    let (map_image, map_srgb, map_channels, map_factor) = (In(map_image), In(map_srgb), In(map_channels), In(map_factor));
    let normal_image = In(normal_image);
    let out_vec = Out(out_vec);
    let out_maps: Vec<Out<f32>> = (0..n_maps).map(|m| Out(*out_maps.add(m))).collect();
    let textures: Vec<Option<Tex>> = (0..n_maps * n_mat).map(|k| tex(*map_image.0.add(k))).collect();
    let normals: Vec<Option<Tex>> = if normal_image.0.is_null() { Vec::new() } else { (0..n_mat).map(|k| tex(normal_image.at(k))).collect() };
    let shade_normals = !lp_tangents.is_null() && !out_vec.0.is_null();
    let perturb = !hp_tangents.is_null() && !normals.is_empty();

    in_ranges(n, threads, |first, last| {
        let mut px = [0.0f32; 4];
        for i in first..last {
            let hf = hit_face.at(i);
            if hf < 0 {
                continue;
            }
            let hf = hf as usize;
            let (u, v) = (hit_u.get(i), hit_v.get(i));
            let bw = [1.0 - u - v, u, v];
            let mut uv = [0.0f64; 2];
            for k in 0..3 {
                uv[0] += bw[k] as f64 * cuv.at(6 * hf + 2 * k);
                uv[1] += bw[k] as f64 * cuv.at(6 * hf + 2 * k + 1);
            }
            let mat = (fmat.at(hf) as usize).min(n_mat.saturating_sub(1));

            if shade_normals {
                let geo = high.normals[hf];
                let mut world = geo;
                if !vn.0.is_null() {
                    let [a, b, c] = high.indices[hf];
                    let s = vn.vec3(a as usize) * bw[0] + vn.vec3(b as usize) * bw[1] + vn.vec3(c as usize) * bw[2];
                    let len = s.len();
                    if len > 1e-30 {
                        let s = s * (1.0 / len);
                        if s.dot(geo) > 0.0 {
                            world = s;
                        }
                    }
                }
                if perturb {
                    let mut ts = Vec3::new(0.0, 0.0, 1.0);
                    if let Some(t) = normals.get(mat).copied().flatten() {
                        let c = bilinear(&t, uv[0], uv[1], false, &lut, &mut px);
                        let f = fit(&px, c, 3);
                        ts = Vec3::new(f[0] * 2.0 - 1.0, f[1] * 2.0 - 1.0, f[2] * 2.0 - 1.0);
                        if green_down != 0 {
                            ts.y = -ts.y;
                        }
                        let len = ts.len();
                        ts = if len > 1e-12 { ts * (1.0 / len) } else { Vec3::new(0.0, 0.0, 1.0) };
                    }
                    let t = hp_t.vec3(3 * hf) * bw[0] + hp_t.vec3(3 * hf + 1) * bw[1] + hp_t.vec3(3 * hf + 2) * bw[2];
                    let b = world.cross(t) * hp_s.get(hf);
                    let p = t * ts.x + b * ts.y + world * ts.z;
                    let len = p.len();
                    if len > 1e-30 {
                        world = p * (1.0 / len);
                    }
                }
                let f = lp_face.at(i) as usize;
                let (w0, w1) = (lp_w.get(2 * i), lp_w.get(2 * i + 1));
                let w2 = 1.0 - w0 - w1;
                let nn = corner_n.vec3(3 * f) * w0 + corner_n.vec3(3 * f + 1) * w1 + corner_n.vec3(3 * f + 2) * w2;
                let tt = lp_t.vec3(3 * f) * w0 + lp_t.vec3(3 * f + 1) * w1 + lp_t.vec3(3 * f + 2) * w2;
                let e = encode_tangent(world, nn, tt, lp_s.get(f));
                out_vec.set(3 * i, e[0]);
                out_vec.set(3 * i + 1, e[1]);
                out_vec.set(3 * i + 2, e[2]);
            }

            for m in 0..n_maps {
                let want = map_channels.at(m) as usize;
                let mut val = [1.0f32; 4];
                if let Some(t) = textures[m * n_mat + mat] {
                    let c = bilinear(&t, uv[0], uv[1], map_srgb.at(m) != 0, &lut, &mut px);
                    val = fit(&px, c, want);
                }
                let base = 4 * (m * n_mat + mat);
                for k in 0..want {
                    out_maps[m].set(want * i + k, val[k] * map_factor.get(base + k));
                }
            }
        }
        0
    });
}

/// lowbias32 (C. Wellons): the integer hash behind the AO sample pattern; `atlas_ao_bake.hash32`
/// is its NumPy twin.
#[inline(always)]
fn hash32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

/// Two numbers in [0, 1) for sample `key`: the shift of its direction lattice.
#[inline(always)]
fn ao_shift(key: u32, seed: u32) -> (f32, f32) {
    let h1 = hash32(key ^ hash32(seed.wrapping_add(0x9e37_79b9)));
    let h2 = hash32(h1 ^ 0x68e3_1da4);
    ((h1 >> 8) as f32 * (1.0 / 16_777_216.0), (h2 >> 8) as f32 * (1.0 / 16_777_216.0))
}

/// Ambient occlusion at points on the scene's own surface (Cycles' AO estimator): of `rays`
/// cosine-weighted directions about the smooth normal, the share that leaves the surface (is
/// above the face) and meets nothing within `distance`. 1 is open, 0 enclosed.
///
/// Sample `i` lies on face `face[i]` at weights `(w0, w1, 1 - w0 - w1)` of its `corners` [F, 3, 3]
/// (scene frame); its normal interpolates `corner_dirs` [F, 3, 3], and `face_dirs` [F, 3] is the
/// unit face normal. A ray leaves from `eps` above the face. Direction `k` is point `k` of a
/// Fibonacci lattice in the unit square, `((k + 0.5) / rays, k / golden ratio)`, shifted by
/// `ao_shift(key[i], seed)` (mod 1) and mapped to the hemisphere by Malley's method, around the
/// basis of Duff et al. 2017: as `atlas_ao_bake.ao_directions`. Returns the number of rays traced.
///
/// # Safety
/// `face`, `key` and `out` hold `n` elements, `w` `2 * n`; faces index the corner arrays.
#[no_mangle]
pub unsafe extern "C" fn jr_ao(
    scene: *const Handle,
    n: usize,
    face: *const i32,
    w: *const f32,
    corners: *const f32,
    corner_dirs: *const f32,
    face_dirs: *const f32,
    key: *const u32,
    rays: u32,
    seed: u32,
    distance: f32,
    eps: f32,
    out: *mut f32,
    threads: usize,
) -> u64 {
    let scene = &*scene;
    let (face, w, key) = (In(face), In(w), In(key));
    let (corners, corner_dirs, face_dirs) = (In(corners), In(corner_dirs), In(face_dirs));
    let out = Out(out);
    let k_rays = rays.max(1);
    const GOLDEN: f32 = 0.618_034;
    in_ranges(n, threads, |first, last| {
        let mut traced = 0u64;
        for i in first..last {
            let f = face.at(i) as usize;
            let (w0, w1) = (w.get(2 * i), w.get(2 * i + 1));
            let w2 = 1.0 - w0 - w1;
            let point = corners.vec3(3 * f) * w0 + corners.vec3(3 * f + 1) * w1 + corners.vec3(3 * f + 2) * w2;
            let ng = face_dirs.vec3(f);
            let mut nrm = corner_dirs.vec3(3 * f) * w0 + corner_dirs.vec3(3 * f + 1) * w1 + corner_dirs.vec3(3 * f + 2) * w2;
            let len = nrm.len();
            nrm = if len > 1e-12 && nrm.dot(ng) > 0.0 { nrm * (1.0 / len) } else { ng };
            if ng.len() == 0.0 {
                out.set(i, 1.0);
                continue;
            }
            // Duff, Burgess, Christensen, Hery, Kensler, Liani, Villemin 2017.
            let sign = if nrm.z >= 0.0 { 1.0f32 } else { -1.0 };
            let a = -1.0 / (sign + nrm.z);
            let b = nrm.x * nrm.y * a;
            let t = Vec3::new(1.0 + sign * nrm.x * nrm.x * a, sign * b, -sign * nrm.x);
            let bt = Vec3::new(b, sign + nrm.y * nrm.y * a, -nrm.y);
            let origin = point + ng * eps;
            let (o1, o2) = ao_shift(key.at(i), seed);
            let mut open = 0u32;
            for k in 0..k_rays {
                let u1 = ((k as f32 + 0.5) / k_rays as f32 + o1).fract();
                let u2 = (k as f32 * GOLDEN + o2).fract();
                let r = u1.sqrt();
                let phi = std::f32::consts::TAU * u2;
                let d = t * (r * phi.cos()) + bt * (r * phi.sin()) + nrm * (1.0 - u1).max(0.0).sqrt();
                if d.dot(ng) <= 0.0 {
                    continue;
                }
                traced += 1;
                if !scene.bvh.intersect_occluded(&Ray::new(origin, d, 0.0, distance)) {
                    open += 1;
                }
            }
            out.set(i, open as f32 / k_rays as f32);
        }
        traced
    })
}
