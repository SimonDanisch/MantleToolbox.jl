"""
    breeze(volume)

The cloud field of the BOMEX simulation in the NanoVDB file `volume`, lit by a sun and
its sky, seen from below as in RayDemo's `Volumes/cloud_bomex.jl`.
"""
function breeze(volume::AbstractString)
    cloud = Hikari.NanoVDBMedium(volume; σ_a = Hikari.RGBSpectrum(0f0), σ_s = Hikari.RGBSpectrum(1500f0),
                                 majorant_res = GeometryBasics.Vec3i(64, 64, 64), g = 0.8f0)
    lo, hi = cloud.bounds.p_min, cloud.bounds.p_max
    extent = Vec3f(hi - lo)
    function scene(device)
        world = Hikari.Scene(; backend = device, hw_accel = false)
        push!(world, GeometryBasics.normal_mesh(GeometryBasics.Rect3f(lo, extent)),
              Hikari.MediumInterface(Hikari.NullMaterial(); inside = cloud))
        sky = Hikari.sunsky_to_envlight(; direction = Vec3f(1, 2, 8), intensity = 2f0, turbidity = 3f0,
                                        below_horizon = :horizon)
        foreach(light -> push!(world, light), sky)
        Hikari.sync!(world)
        return world
    end
    return Shot(scene; eye = extent .* Vec3f(0.5, 0.5, -0.4), target = (0, 0, extent[3]), fov = 31,
                max_depth = 100, has_infinite_lights = true, sensor = Hikari.PixelSensor(; iso = 100, whitebalance = 6500),
                outside = (lo, hi))
end
