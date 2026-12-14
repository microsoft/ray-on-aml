import shlex


def parse_ray_start_args(args):
    return shlex.split(args)


def ray_start_head_command(args):
    return ["ray", "start", "--head", "--port=6379", *parse_ray_start_args(args)]


def ray_start_worker_command(master_ip, args):
    return [
        "ray",
        "start",
        "--address={}:6379".format(master_ip),
        *parse_ray_start_args(args),
    ]


def build_ray_start_config(job_timeout, master_ip_env_name, world_rank_env_name,
                           head_args, worker_args):
    return {
        "job_timeout": job_timeout,
        "master_ip_env_name": master_ip_env_name,
        "world_rank_env_name": world_rank_env_name,
        "ray_start_head_args": parse_ray_start_args(head_args),
        "ray_start_worker_args": parse_ray_start_args(worker_args),
    }
