import("core.base.scheduler")
import("private.async.jobpool")
import("async.jobgraph")
import("async.runjobs")

local function is_empty_folder(dir)
    if os.exists(dir) and not os.isfile(dir) then
        for _, v in ipairs(os.filedirs(path.join(dir, '*'))) do
            return false
        end
        return true
    else
        return true
    end
end
local function git_clone_or_pull(git_address, subdir, branch)
    local args
    if is_empty_folder(subdir) then
        args = {'clone', git_address}
        if branch then
            table.insert(args, '-b')
            table.insert(args, branch)
        end
        table.insert(args, path.translate(subdir))
    else
        args = {'-C', subdir, 'pull'}
    end
    local done = false
    print("pulling " .. git_address)
    for i = 1, 4, 1 do
        try {function()
            os.execv('git', args)
            done = true
        end}
        if done then
            return
        end
    end
    utils.error("git clone error.")
    os.exit(1)
end

local ext_path = path.join(os.projectdir(), "ext")
if not os.exists(ext_path) then
    os.mkdir(ext_path)
end
local lc_path = path.join(ext_path, "LuisaCompute")
function install_lc()
    ------------------------------ git ------------------------------
    print("Clone extensions? (y/n)")
    local clone_lc = io.read()
    if clone_lc == 'Y' or clone_lc == 'y' then
        print("git...")
        local jobs = jobgraph.new()
        local function add_git_job(job_name, subdir, git_address, branch)
            return jobs:add(job_name, function(index, total, opt)
                git_clone_or_pull(git_address, subdir, branch)
            end)
        end
        jobs:add("LuisaCompute", function()
            local rev = io.readfile(path.join(ext_path, "LuisaCompute.commit")):trim()
            if is_empty_folder(lc_path) then
                os.execv("git", {"clone", "-c", "core.longpaths=true", "--no-checkout",
                                 "https://github.com/LuisaGroup/LuisaCompute.git", lc_path})
            else
                os.execv("git", {"-C", lc_path, "fetch", "origin", rev})
            end
            os.execv("git", {"-C", lc_path, "checkout", "--detach", rev})
            os.execv("git", {"-C", lc_path, "-c",
                             "submodule.src/ext/spirv-headers.url=https://github.com/KhronosGroup/SPIRV-Headers.git",
                             "submodule", "update", "--init", "--recursive"})
        end)
        ------------------------------ Extensions ------------------------------
        add_git_job("implot", path.join(ext_path, "implot"), "https://github.com/epezent/implot.git")
        add_git_job("nlohmann_json", path.join(ext_path, "nlohmann_json"), "https://github.com/nlohmann/json.git")
        add_git_job("eigen", path.join(ext_path, "eigen"), "https://gitlab.com/libeigen/eigen.git", "3.4")
        add_git_job("polyscope", path.join(ext_path, "polyscope"), "https://github.com/MaxwellGengYF/polyscope.git")
        add_git_job("glm", path.join(ext_path, "glm"), "https://github.com/icaven/glm.git")
        add_git_job("glad", path.join(ext_path, "glad"), "https://github.com/Dav1dde/glad.git")


        runjobs("git", jobs, {
            comax = 1000,
            timeout = -1,
            timer = function(running_jobs_indices)
                utils.error("git timeout.")
            end
        })
    end
end

function main(...)
    install_lc(...)
end