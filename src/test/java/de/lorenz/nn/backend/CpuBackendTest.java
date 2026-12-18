package de.lorenz.nn.backend;

/** Alle Tests aus BackendContractTest, ausgeführt mit dem CpuBackend. */
class CpuBackendTest extends BackendContractTest {

    private final Backend backend = new CpuBackend();

    @Override
    protected Backend backend() {
        return backend;
    }
}
