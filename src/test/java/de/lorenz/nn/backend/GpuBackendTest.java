package de.lorenz.nn.backend;

/** Alle Tests aus BackendContractTest, ausgeführt mit dem GpuBackend (TornadoVM, Metal). */
class GpuBackendTest extends BackendContractTest {

    private final Backend backend = new GpuBackend();

    @Override
    protected Backend backend() {
        return backend;
    }
}
