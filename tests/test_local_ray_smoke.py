import ray


def test_local_ray_remote_task():
    ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False)
    try:
        @ray.remote
        def add(left, right):
            return left + right

        assert ray.get(add.remote(20, 22), timeout=30) == 42
    finally:
        ray.shutdown()
