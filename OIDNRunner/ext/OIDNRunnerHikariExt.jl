module OIDNRunnerHikariExt

import Hikari, Mantle, OIDNRunner

struct FilmDenoiser <: Hikari.Denoiser
    tilesize::Int
end

OIDNRunner.hikari_denoiser(; tilesize=512) = FilmDenoiser(tilesize)

Hikari.denoise_guide_grid(::FilmDenoiser, ::Hikari.Film, grid::Int) = min(grid, 1)

function Hikari.fill_denoise_guides!(::FilmDenoiser, film::Hikari.Film, scene, camera;
                                     has_infinite_lights, grid)
    Hikari.launch_single_ray_guides!(film, scene, camera; has_infinite_lights)
    return film
end

struct FilmPlan{A}
    runner::OIDNRunner.OIDNDenoiser
    filtered::A
    memory::Hikari.DeviceMemory
end

function Hikari.free!(plan::FilmPlan)
    try
        close(plan.runner)
    finally
        Hikari.free!(plan.memory)
    end
    return nothing
end

function Hikari.denoise_plan!(film::Hikari.Film, config::FilmDenoiser)
    cached = film.denoise_plan[]
    cached isa FilmPlan && cached.runner.tilesize == config.tilesize && return cached
    if cached !== nothing
        Hikari.free!(cached)
        film.denoise_plan[] = nothing
    end
    backend = Mantle.KA.get_backend(film.framebuffer)
    runner = OIDNRunner.OIDNDenoiser(; backend, precision=Float32, tilesize=config.tilesize)
    memory = Hikari.DeviceMemory(backend)
    try
        filtered = Hikari.alloc!(memory, eltype(film.framebuffer), size(film.framebuffer))
        plan = FilmPlan(runner, filtered, memory)
        film.denoise_plan[] = plan
        return plan
    catch
        Hikari.free!(memory)
        rethrow()
    end
end

function Hikari.denoise!(film::Hikari.Film, config::FilmDenoiser)
    plan = Hikari.denoise_plan!(film, config)
    OIDNRunner.denoise!(plan.runner, plan.filtered, film.framebuffer, film.albedo, film.normal;
                       clean_aux=true)
    copyto!(film.framebuffer, plan.filtered)
    return film
end

end
