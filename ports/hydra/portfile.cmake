vcpkg_from_github(
    OUT_SOURCE_PATH SOURCE_PATH
    REPO ericwait/hydra-image-processor
    REF "v${VERSION}"
    SHA512 0 # updated by scripts/update-vcpkg-files.py on release
    HEAD_REF main
)

vcpkg_cmake_configure(
    SOURCE_PATH "${SOURCE_PATH}"
    OPTIONS
        -DHYDRA_BUILD_TESTS=OFF
        -DHYDRA_BUILD_BINDINGS=OFF
        -DHYDRA_INSTALL_CXX=ON
)

vcpkg_cmake_build()

vcpkg_cmake_install()

vcpkg_cmake_config_fixup(PACKAGE_NAME Hydra CONFIG_PATH lib/cmake/Hydra)

file(REMOVE_RECURSE "${CURRENT_PACKAGES_DIR}/debug/include")

file(INSTALL "${SOURCE_PATH}/LICENSE.md" DESTINATION "${CURRENT_PACKAGES_DIR}/share/${PORT}" RENAME copyright)
