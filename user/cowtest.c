#include "kernel/types.h"
#include "kernel/stat.h"
#include "user/user.h"

#define PGSIZE 4096

struct benchmark_class {
    char name;      // Class identifier ('S', 'W', 'A', 'B')
    int pages;      // Number of 4 KB pages allocated for the workload
    int iterations; // Number of concurrent forks to spawn and hold in RAM
};

struct log_entry {
  int iter;
  int mem_kb;
  int consumed_kb;
  int faults;
};

// Aligns the program break (heap top) to a 4 KB page boundary.
// Earlier calls to malloc() can leave the heap unaligned; aligning ensures
// that offsets like (i * PGSIZE) map cleanly to distinct physical pages.
// Returns the number of padding bytes added, or -1 if sbrk() fails.
static int
align_heap_page(void)
{
    uint64 cur = (uint64)sbrk(0);
    int pad = (int)((PGSIZE - (cur % PGSIZE)) % PGSIZE);
    if (pad > 0) {
        if (sbrk(pad) == SBRK_ERROR)
            return -1;
    }
    return pad;
}

// Basic sanity check before running heavy benchmarks.
// Allocates one page, writes 42 in the parent, forks, overwrites with 99
// in the child, and confirms the parent still sees 42.
void
test_isolation(void)
{
    printf("Testing memory isolation...\n");
    uint *arr = (uint*) malloc(PGSIZE);
    arr[0] = 42;

    int pid = fork();
    if (pid == 0) {
        // Child write triggers a store page fault under COW (or writes to private copy in baseline)
        arr[0] = 99;
        exit(0);
    } else {
        wait(0);
        // Parent must still read its original value (42)
        if (arr[0] != 42) {
            printf("FATAL ERROR: Isolation failed.\n");
            exit(1);
        }
        printf("OK: Isolation validated.\n\n");
    }
    free(arr);
}

// ============================================================================
// Test 1: Dense Write Overhead
// ============================================================================
// Allocates 1000 pages (4000 KB) in the parent and forces the child to write
// to every single page. Under COW, this maximizes store page faults (1000);
// under the baseline kernel, pages are already copied eagerly at fork().
void
test_dense_write_overhead(void)
{
    const int pages = 1000;
    const int sz = pages * PGSIZE; // 1000 pages * 4 KB = 4000 KB
    int p2c[2];

    printf("=== Test 1: test_dense_write_overhead ===\n");
    printf("[Parent] Allocating %d pages (%d KB)...\n", pages, sz / 1024);

    int pad = align_heap_page();
    if (pad < 0) {
        printf("ERROR: Failed to align heap.\n");
        exit(1);
    }

    char *buf = sbrk(sz);
    if (buf == SBRK_ERROR) {
        printf("ERROR: sbrk(%d) failed.\n", sz);
        exit(1);
    }

    // Touch every byte so the kernel maps real physical frames before fork()
    memset(buf, 'A', sz);

    int mem_antes_fork = freemem();

    if (pipe(p2c) < 0) {
        printf("ERROR: pipe() failed.\n");
        sbrk(-(sz + pad));
        exit(1);
    }

    int pid = fork();
    if (pid < 0) {
        printf("ERROR: fork() failed.\n");
        close(p2c[0]);
        close(p2c[1]);
        sbrk(-(sz + pad));
        exit(1);
    }

    if (pid == 0) {
        // Synchronization barrier: reading from the pipe resolves any COW fault
        // on the child's user stack before we start sampling metrics.
        char sync_byte = 0;
        close(p2c[1]);
        if (read(p2c[0], &sync_byte, 1) != 1) {
            printf("ERROR [Child]: Synchronization failed.\n");
            exit(1);
        }
        close(p2c[0]);
        pause(1); // Yield briefly so the parent is already blocked in wait()

        // Capture baseline metrics right before the write loop
        int mem_antes = freemem();
        int faults_antes = cowfaults();
        int t_inicio = uptime();

        // Touch the first byte of every page
        for (int i = 0; i < pages; i++) {
            buf[i * PGSIZE] = 'B';
        }

        // Capture post-loop metrics while the child still holds all pages
        int t_fim = uptime();
        int mem_depois = freemem();
        int faults_depois = cowfaults();

        int delta_ticks = t_fim - t_inicio;
        int delta_bytes = mem_antes - mem_depois;
        int delta_pages = delta_bytes / PGSIZE;
        int delta_faults = faults_depois - faults_antes;

        printf("[Child] Dense write loop completed:\n");
        printf("    Elapsed time:             %d ticks\n", delta_ticks);
        printf("    Free RAM before loop:     %d KB\n", mem_antes / 1024);
        printf("    Free RAM after loop:      %d KB\n", mem_depois / 1024);
        printf("    Consumed RAM (delta):     %d KB (%d pages)\n", delta_bytes / 1024, delta_pages);
        printf("    COW Page Faults (delta):  %d (expected with COW: %d)\n", delta_faults, pages);

        if (delta_faults == 0 && delta_pages == 0) {
            printf("    NOTE [Child]: Baseline kernel detected (eager copy; 0 COW faults).\n");
        } else if (delta_faults != pages || delta_pages != pages) {
            printf("FAIL [Child]: Expected %d faults and %d pages, got %d faults and %d pages.\n",
                   pages, pages, delta_faults, delta_pages);
            exit(1);
        }

        exit(0);
    }

    // Release the child process and wait for it to finish
    close(p2c[0]);
    if (write(p2c[1], "G", 1) != 1) {
        printf("ERROR [Parent]: Failed to signal child.\n");
        exit(1);
    }
    close(p2c[1]);

    int status = 0;
    wait(&status);
    if (status != 0) {
        printf("FAIL: Child process exited with error (%d).\n", status);
        sbrk(-(sz + pad));
        exit(1);
    }

    // Verify that none of the parent's 1000 pages were overwritten by the child
    for (int i = 0; i < pages; i++) {
        if (buf[i * PGSIZE] != 'A') {
            printf("FAIL [Parent]: Page %d corrupted (value=%d, expected=%d).\n",
                   i, buf[i * PGSIZE], 'A');
            sbrk(-(sz + pad));
            exit(1);
        }
    }

    // Confirm that all physical pages allocated to the child were freed on exit()
    int mem_apos_wait = freemem();
    printf("[Parent] After wait(): Free RAM = %d KB (before fork: %d KB, delta: %d KB)\n",
           mem_apos_wait / 1024, mem_antes_fork / 1024,
           (mem_antes_fork - mem_apos_wait) / 1024);

    if (sbrk(-(sz + pad)) == SBRK_ERROR) {
        printf("ERROR: sbrk(-sz) failed.\n");
        exit(1);
    }

    printf("PASS: test_dense_write_overhead validated.\n\n");
}

// ============================================================================
// Test 2: Sparse Modification
// ============================================================================
// Allocates 100 pages (400 KB) and modifies only even-indexed pages in the
// child. Under COW, only 50 pages are duplicated (4 KB granularity);
// under the baseline kernel, all 100 pages were already copied at fork().
void
test_sparse_modification(void)
{
    const int total_pages = 100;
    const int expected_cow_pages = 50; // Even indices only: 0, 2, 4, ..., 98
    const int sz = total_pages * PGSIZE; // 400 KB
    const char base_val = 0x55;
    const char mod_val = 0x2A;
    int p2c[2];

    printf("=== Test 2: test_sparse_modification ===\n");
    printf("[Parent] Allocating %d pages (%d KB) with base value 0x%x...\n",
           total_pages, sz / 1024, base_val);

    int pad = align_heap_page();
    if (pad < 0) {
        printf("ERROR: Failed to align heap.\n");
        exit(1);
    }

    char *buf = sbrk(sz);
    if (buf == SBRK_ERROR) {
        printf("ERROR: sbrk(%d) failed.\n", sz);
        exit(1);
    }

    memset(buf, base_val, sz);

    if (pipe(p2c) < 0) {
        printf("ERROR: pipe() failed.\n");
        sbrk(-(sz + pad));
        exit(1);
    }

    int pid = fork();
    if (pid < 0) {
        printf("ERROR: fork() failed.\n");
        close(p2c[0]);
        close(p2c[1]);
        sbrk(-(sz + pad));
        exit(1);
    }

    if (pid == 0) {
        // Wait for parent signal so stack COW faults occur outside the timed window
        char sync_byte = 0;
        close(p2c[1]);
        if (read(p2c[0], &sync_byte, 1) != 1) {
            printf("ERROR [Child]: Synchronization failed.\n");
            exit(1);
        }
        close(p2c[0]);
        pause(1);

        int mem_antes = freemem();
        int faults_antes = cowfaults();
        int t_inicio = uptime();

        // Step by 2 pages: modify even pages and leave odd pages untouched
        for (int i = 0; i < total_pages; i += 2) {
            buf[i * PGSIZE] = mod_val;
        }

        int t_fim = uptime();
        int mem_depois = freemem();
        int faults_depois = cowfaults();

        int delta_ticks = t_fim - t_inicio;
        int delta_bytes = mem_antes - mem_depois;
        int delta_pages = delta_bytes / PGSIZE;
        int delta_faults = faults_depois - faults_antes;

        printf("[Child] Interleaved write (even pages) completed:\n");
        printf("    Elapsed time:             %d ticks\n", delta_ticks);
        printf("    Free RAM before:          %d KB\n", mem_antes / 1024);
        printf("    Free RAM after:           %d KB\n", mem_depois / 1024);
        printf("    Consumed RAM (delta):     %d KB (%d pages | expected with COW: %d KB / %d pages)\n",
               delta_bytes / 1024, delta_pages,
               (expected_cow_pages * PGSIZE) / 1024, expected_cow_pages);
        printf("    COW Page Faults (delta):  %d (expected with COW: %d)\n",
               delta_faults, expected_cow_pages);

        // Check that the child sees mod_val on even pages and base_val on odd pages
        for (int i = 0; i < total_pages; i++) {
            char esperado = (i % 2 == 0) ? mod_val : base_val;
            if (buf[i * PGSIZE] != esperado) {
                printf("FAIL [Child]: Page %d has 0x%x (expected 0x%x).\n",
                       i, buf[i * PGSIZE], esperado);
                exit(1);
            }
        }

        if (delta_faults == 0 && delta_pages == 0) {
            printf("    NOTE [Child]: Baseline kernel detected (eager copy; 0 COW faults).\n");
        } else if (delta_faults != expected_cow_pages || delta_pages != expected_cow_pages) {
            printf("FAIL [Child]: Incorrect COW granularity! Faults=%d, Pages=%d (expected=%d).\n",
                   delta_faults, delta_pages, expected_cow_pages);
            exit(1);
        }

        exit(0);
    }

    close(p2c[0]);
    if (write(p2c[1], "G", 1) != 1) {
        printf("ERROR [Parent]: Failed to signal child.\n");
        exit(1);
    }
    close(p2c[1]);

    int status = 0;
    wait(&status);
    if (status != 0) {
        printf("FAIL: Child process exited with error (%d).\n", status);
        sbrk(-(sz + pad));
        exit(1);
    }

    // Confirm all 100 pages in the parent still hold the original base_val
    for (int i = 0; i < total_pages; i++) {
        if (buf[i * PGSIZE] != base_val) {
            printf("FAIL [Parent]: Isolation violated on page %d (value=0x%x, expected=0x%x).\n",
                   i, buf[i * PGSIZE], base_val);
            sbrk(-(sz + pad));
            exit(1);
        }
    }

    printf("[Parent] All %d original pages (even and odd) intact.\n", total_pages);

    if (sbrk(-(sz + pad)) == SBRK_ERROR) {
        printf("ERROR: sbrk(-sz) failed.\n");
        exit(1);
    }

    printf("PASS: test_sparse_modification validated.\n\n");
}

// ============================================================================
// Test 3: Distributed Parallel Search
// ============================================================================
// Forks 4 worker processes over a 4 MB integer array (16 MB logical footprint).
// Each worker scans a 1 MB slice for the target value 42. Under COW, the 3 pure
// readers allocate 0 extra pages and only the winning writer triggers 1 fault.
void
test_parallel_search(void)
{
    const int nworkers = 4;
    const int total_bytes = 4 * 1024 * 1024; // 4 MB (1024 pages of 4 KB)
    const int total_ints = total_bytes / (int)sizeof(int);
    const int chunk_ints = total_ints / nworkers; // 1 MB slice per worker
    const int target_idx = (total_ints / 2) + 12345; // Placed in worker 2's slice
    const int winner_start = (target_idx / chunk_ints) * chunk_ints;

    // Four pipe barriers keep all 4 children synchronized and alive in RAM
    // while the parent samples peak memory usage and fault counts.
    int ready_pipe[2], go_pipe[2], done_pipe[2], exit_pipe[2];

    printf("=== Test 3: test_parallel_search ===\n");
    printf("[Parent] Allocating %d KB array (%d ints) with target 42 at index %d...\n",
           total_bytes / 1024, total_ints, target_idx);

    int pad = align_heap_page();
    if (pad < 0) {
        printf("ERROR: Failed to align heap.\n");
        exit(1);
    }

    int *vec = (int *)sbrk(total_bytes);
    if ((char *)vec == SBRK_ERROR) {
        printf("ERROR: sbrk(%d) failed.\n", total_bytes);
        exit(1);
    }

    // Populate physical pages with zeros and plant the search key at target_idx
    memset(vec, 0, total_bytes);
    vec[target_idx] = 42;

    if (pipe(ready_pipe) < 0 || pipe(go_pipe) < 0 ||
        pipe(done_pipe) < 0 || pipe(exit_pipe) < 0) {
        printf("ERROR: pipe() failed.\n");
        sbrk(-(total_bytes + pad));
        exit(1);
    }

    int mem_antes_forks = freemem();

    // Spawn all 4 worker processes concurrently
    for (int c = 0; c < nworkers; c++) {
        int pid = fork();
        if (pid < 0) {
            printf("ERROR: fork() failed on child %d.\n", c);
            exit(1);
        }
        if (pid == 0) {
            close(ready_pipe[0]);
            close(go_pipe[1]);
            close(done_pipe[0]);
            close(exit_pipe[1]);

            int start = c * chunk_ints;
            int end = start + chunk_ints;
            char token = 0;

            // Barrier 1: touch local stack variables and notify parent we are ready
            token = 'R';
            if (write(ready_pipe[1], &token, 1) != 1)
                exit(1);

            // Barrier 2: wait until all 4 workers are ready before scanning
            if (read(go_pipe[0], &token, 1) != 1)
                exit(1);

            // Read-only scan across this worker's assigned 1 MB slice
            int found_idx = -1;
            for (int i = start; i < end; i++) {
                if (vec[i] == 42) {
                    found_idx = i;
                    break;
                }
            }

            char result = '0'; // '0' = pure reader, '1' = found target and wrote
            if (found_idx != -1) {
                // Only the winning worker performs a single write
                vec[start] = found_idx;
                if (vec[start] != found_idx)
                    exit(1);
                result = '1';
            }

            // Barrier 3: report completion and stay alive so parent can read freemem()
            if (write(done_pipe[1], &result, 1) != 1)
                exit(1);

            // Barrier 4: wait for parent permission before calling exit()
            if (read(exit_pipe[0], &token, 1) != 1)
                exit(1);

            close(ready_pipe[1]);
            close(go_pipe[0]);
            close(done_pipe[1]);
            close(exit_pipe[0]);
            exit(0);
        }
    }

    close(ready_pipe[1]);
    close(go_pipe[0]);
    close(done_pipe[1]);
    close(exit_pipe[0]);

    // Wait for all 4 workers to pass Barrier 1
    for (int c = 0; c < nworkers; c++) {
        char tok = 0;
        if (read(ready_pipe[0], &tok, 1) != 1) {
            printf("ERROR [Parent]: Ready barrier failed.\n");
            exit(1);
        }
    }

    // Measure structural fork overhead while all 4 children are resident in RAM
    int mem_apos_forks = freemem();
    printf("[Parent] %d children active concurrently (4 x 4 MB = 16 MB logical).\n", nworkers);
    printf("    Fork memory overhead: %d KB (full eager copy: %d KB)\n",
           (mem_antes_forks - mem_apos_forks) / 1024, (nworkers * total_bytes) / 1024);

    // Snapshot baseline immediately before releasing workers at Barrier 2
    int mem_antes = freemem();
    int faults_antes = cowfaults();
    int t_inicio = uptime();

    char go_buf[4] = {'G', 'G', 'G', 'G'};
    if (write(go_pipe[1], go_buf, nworkers) != nworkers) {
        printf("ERROR [Parent]: Failed to release children.\n");
        exit(1);
    }

    // Collect results at Barrier 3 while all 4 workers are still resident in RAM
    int finders = 0;
    int readers = 0;
    for (int c = 0; c < nworkers; c++) {
        char res = 0;
        if (read(done_pipe[0], &res, 1) != 1) {
            printf("ERROR [Parent]: Done barrier failed.\n");
            exit(1);
        }
        if (res == '1')
            finders++;
        else
            readers++;
    }

    int t_fim = uptime();
    int mem_depois = freemem();
    int faults_depois = cowfaults();

    // Release all 4 workers at Barrier 4 so they can terminate cleanly
    char exit_buf[4] = {'E', 'E', 'E', 'E'};
    if (write(exit_pipe[1], exit_buf, nworkers) != nworkers) {
        printf("ERROR [Parent]: Failed to terminate children.\n");
        exit(1);
    }

    close(ready_pipe[0]);
    close(go_pipe[1]);
    close(done_pipe[0]);
    close(exit_pipe[1]);

    for (int c = 0; c < nworkers; c++) {
        int st = 0;
        wait(&st);
        if (st != 0) {
            printf("FAIL [Parent]: Child exited with error %d.\n", st);
            sbrk(-(total_bytes + pad));
            exit(1);
        }
    }

    int delta_ticks = t_fim - t_inicio;
    int delta_bytes = mem_antes - mem_depois;
    int delta_pages = delta_bytes / PGSIZE;
    int delta_faults = faults_depois - faults_antes;
    int is_baseline = (delta_faults == 0 && delta_bytes == 0);
    int reader_extra_bytes = is_baseline ? 0 : (delta_bytes - (finders * PGSIZE));

    printf("[Parent] Parallel search completed (%d pure readers, %d winning writer):\n",
           readers, finders);
    printf("    Elapsed time:                  %d ticks\n", delta_ticks);
    printf("    Free RAM before search:        %d KB\n", mem_antes / 1024);
    printf("    Free RAM after search:         %d KB\n", mem_depois / 1024);
    printf("    Total extra RAM (search):      %d bytes (%d page)\n", delta_bytes, delta_pages);
    printf("    Extra RAM for %d readers:       %d bytes (expected: 0 bytes)\n", readers, reader_extra_bytes);
    printf("    COW Page Faults (delta):       %d (expected with COW: <= 1)\n", delta_faults);

    // Ensure the parent's slice start still holds 0 and target_idx still holds 42
    if (vec[winner_start] != 0 || vec[target_idx] != 42) {
        printf("FAIL [Parent]: Parent memory modified (vec[%d]=%d, vec[%d]=%d).\n",
               winner_start, vec[winner_start], target_idx, vec[target_idx]);
        sbrk(-(total_bytes + pad));
        exit(1);
    }

    if (finders != 1 || readers != nworkers - 1) {
        printf("FAIL: Expected 1 winner and %d readers, got %d and %d.\n",
               nworkers - 1, finders, readers);
        sbrk(-(total_bytes + pad));
        exit(1);
    }

    if (is_baseline) {
        printf("    NOTE [Parent]: Baseline kernel detected (eager copy; 0 COW faults during search).\n");
    } else if (delta_faults > 1 || reader_extra_bytes != 0) {
        printf("FAIL: Expected <= 1 COW fault and 0 extra bytes for readers (got faults=%d, extra_readers=%d).\n",
               delta_faults, reader_extra_bytes);
        sbrk(-(total_bytes + pad));
        exit(1);
    }

    if (sbrk(-(total_bytes + pad)) == SBRK_ERROR) {
        printf("ERROR: sbrk(-sz) failed.\n");
        exit(1);
    }

    printf("PASS: test_parallel_search validated.\n\n");
}

// ============================================================================
// NPB-Inspired Memory Accumulation Benchmark Runner (Classes S, W, A, B)
// ============================================================================
// Pre-allocates cls.pages in the parent, then spawns cls.iterations child
// processes that remain alive in RAM (held by a pipe barrier) until the end
// of the class. On stock xv6, Free RAM drops linearly with each iteration;
// under COW, physical memory consumption remains minimal.
void
run_class(struct benchmark_class cls)
{
    const int log_step = 1000000; // Log telemetry every 10 concurrent processes
    int ack_pipe[2];
    int hold_pipe[2];

    printf("--- Running Class %c ---\n", cls.name);
    printf("    Workload: %d pages (~%d KB/proc) | Concurrent Forks: %d\n",
           cls.pages, (cls.pages * PGSIZE) / 1024, cls.iterations);

    int sz = PGSIZE * cls.pages;
    char *p = sbrk(sz);
    if (p == (char*)-1) {
        printf("ERROR: Out of memory!\n");
        return;
    }

    if (pipe(ack_pipe) < 0 || pipe(hold_pipe) < 0) {
        printf("ERROR: pipe() failed!\n");
        sbrk(-sz);
        return;
    }

    // Materialize all pages in physical RAM before starting the fork loop
    memset(p, 'A', sz);

    int mem_antes = freemem();
    int faults_antes = cowfaults();
    int log_faults = 0; // Tracks extra COW faults caused by printf() stack writes
    int start_time = uptime();
    int spawned = 0;

    int f0_before = cowfaults();
    printf("    [Log] Tick: 0 | Iter: 0 | Free RAM: %d KB | Consumed: 0 KB | Faults: 0\n",
           mem_antes / 1024);
    log_faults += (cowfaults() - f0_before);

    for (int i = 0; i < cls.iterations; i++) {
        int pid = fork();
        if (pid < 0) {
            printf("    [Stop] fork() failed at iteration %d (Free RAM: %d KB)\n",
                   i, freemem() / 1024);
            break;
        }
        if (pid == 0) {
            close(ack_pipe[0]);
            close(hold_pipe[1]);

            // Touch 1 byte to trigger a deterministic COW fault on the data page
            p[0] = 'X';

            // Notify parent that this child is active and holding its memory
            char token = 'K';
            if (write(ack_pipe[1], &token, 1) != 1)
                exit(1);

            // Stay resident in RAM until parent closes hold_pipe[1]
            if (read(hold_pipe[0], &token, 1) < 0)
                exit(1);

            close(ack_pipe[1]);
            close(hold_pipe[0]);
            exit(0);
        } else {
            // Wait until child confirms it touched p[0] and is resident in RAM
            char token = 0;
            if (read(ack_pipe[0], &token, 1) != 1) {
                printf("ERROR: ack_pipe read failed at iteration %d\n", i);
                break;
            }
            spawned++;

            if (spawned % log_step == 0 || i == cls.iterations - 1) {
                int now = uptime();
                int mem_atual = freemem();
                int f_before_print = cowfaults();
                int workload_faults = (f_before_print - faults_antes) - log_faults;

                printf("    [Log] Tick: %d | Iter: %d | Free RAM: %d KB | Consumed: %d KB | Faults: %d\n",
                       now - start_time,
                       spawned,
                       mem_atual / 1024,
                       (mem_antes - mem_atual) / 1024,
                       workload_faults);

                // Accumulate stack COW faults triggered by this printf()
                log_faults += (cowfaults() - f_before_print);
            }
        }
    }

    // Sample peak metrics while all spawned children are still alive in RAM
    int end_time = uptime();
    int mem_pico = freemem();
    int faults_depois = cowfaults();
    int total_ticks = end_time - start_time;
    int net_faults = (faults_depois - faults_antes) - log_faults;

    // Release all held children and wait for them to exit cleanly
    close(hold_pipe[1]);
    close(ack_pipe[0]);
    close(ack_pipe[1]);
    close(hold_pipe[0]);

    for (int j = 0; j < spawned; j++) {
        wait(0);
    }

    int mem_depois = freemem();

    printf("Class %c Results:\n", cls.name);
    printf("    Active Children Reached:   %d / %d\n", spawned, cls.iterations);
    printf("    Time:                      %d ticks\n", total_ticks);
    printf("    Free RAM (Before):         %d KB\n", mem_antes / 1024);
    printf("    Free RAM (Peak):           %d KB\n", mem_pico / 1024);
    printf("    Peak RAM Consumed:         %d KB\n", (mem_antes - mem_pico) / 1024);
    printf("    Free RAM (After Cleanup):  %d KB\n", mem_depois / 1024);
    printf("    Intercepted Page Faults:   %d\n\n", net_faults);

    // Release the workload buffer before running the next benchmark class
    sbrk(-sz);
}

int
main(int argc, char *argv[])
{
    // Always validate basic page isolation before running stress benchmarks
    test_isolation();

    // Workload classes scaled to xv6 NPROC (64) and physical RAM (128 MB)
    struct benchmark_class classes[] = {
        {'S', 20,  50}, // Small:       80 KB/proc  * 50 =   4,000 KB (~4 MB)
        {'W', 100, 50}, // Workstation: 400 KB/proc * 50 =  20,000 KB (~20 MB)
        {'A', 300, 50}, // Class A:   1,200 KB/proc * 50 =  60,000 KB (~60 MB)
        {'B', 700, 50}, // Class B:   2,800 KB/proc * 50 = 140,000 KB (~140 MB -> OOM on stock xv6)
    };

    int num_classes = sizeof(classes) / sizeof(classes[0]);

    // Dispatch a specific scenario or class when passed via CLI argument
    if (argc > 1) {
        if (strcmp(argv[1], "dense") == 0) {
            test_dense_write_overhead();
            exit(0);
        } else if (strcmp(argv[1], "sparse") == 0) {
            test_sparse_modification();
            exit(0);
        } else if (strcmp(argv[1], "parallel") == 0) {
            test_parallel_search();
            exit(0);
        } else if (strcmp(argv[1], "all") == 0) {
            test_dense_write_overhead();
            test_sparse_modification();
            test_parallel_search();
            exit(0);
        }

        char target = argv[1][0];
        for (int i = 0; i < num_classes; i++) {
            if (classes[i].name == target) {
                run_class(classes[i]);
                exit(0);
            }
        }
    } else {
        // Default: run all three behavioral scenarios followed by Classes S..B
        test_dense_write_overhead();
        test_sparse_modification();
        test_parallel_search();
        for (int i = 0; i < num_classes; i++) {
            run_class(classes[i]);
        }
    }

    exit(0);
}

