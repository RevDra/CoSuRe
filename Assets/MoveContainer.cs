using CoSuRe;
using UnityEngine;

public class MoveContainer : MonoBehaviour
{
    public float speed = 4.0f;      // Tốc độ xe chạy (4 mét/giây)
    public float startZ = -15.0f;   // Vị trí xuất phát trước cổng
    public float endZ = 20.0f;      // Vị trí kết thúc sau khi qua cổng

    [Header("Auto Convoy Spawner")]
    [Tooltip("If damaged prefabs exist in Resources/DamagedContainers, automatically spawn 20ft/40ft Truck_Rig convoy along Z at X = -5.")]
    public bool autoSpawnDamagedConvoy = true;
    public float laneX = -5.0f;
    public float convoyGapZ = 7.5f;
    public string damagedResourcesFolder = "DamagedContainers";

    private void Start()
    {
        if (!autoSpawnDamagedConvoy)
        {
            return;
        }

        ContainerSpawner existingSpawner = FindFirstObjectByType<ContainerSpawner>();
        if (existingSpawner != null)
        {
            gameObject.SetActive(false);
            return;
        }

        GameObject[] damagedPrefabs = Resources.LoadAll<GameObject>(damagedResourcesFolder);
        if (damagedPrefabs == null || damagedPrefabs.Length == 0)
        {
            // No generated damaged prefabs yet: continue moving this single container as before.
            return;
        }

        GameObject spawnerObj = new GameObject("ContainerSpawner");
        ContainerSpawner spawner = spawnerObj.AddComponent<ContainerSpawner>();
        spawner.laneX = laneX;
        spawner.spawnY = transform.position.y;
        spawner.startZ = startZ;
        spawner.endZ = endZ;
        spawner.speed = speed;
        spawner.minBumperGap = convoyGapZ;
        spawner.resourcesFolder = damagedResourcesFolder;
        spawner.autoLoadFromResources = true;
        spawner.InitializeConvoyIfNeeded();

        gameObject.SetActive(false);
    }

    private void Update()
    {
        // Di chuyển thẳng dọc theo trục Z của thế giới 3D
        transform.Translate(Vector3.forward * speed * Time.deltaTime, Space.World);

        // Khi chạy qua khỏi cổng thì tự động quay lại điểm xuất phát
        if (transform.position.z > endZ)
        {
            Vector3 pos = transform.position;
            pos.x = laneX;
            pos.z = startZ;
            transform.position = pos;
        }
    }
}
